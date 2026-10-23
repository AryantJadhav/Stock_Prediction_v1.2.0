"""Pushes live quotes and candles to connected screens.

One socket per screen, JSON text frames.

  client -> server
    {"type":"auth","token":"<app session token>"}                 first message, within 10s
    {"type":"subscribe","symbol":"RELIANCE","exchange":"NC","timeframe":"1m","limit":300}
    {"type":"unsubscribe","symbol":"RELIANCE","exchange":"NC","timeframe":"1m"}   (timeframe optional)
    {"type":"watch","symbols":["TCS",...],"exchanges":["NC","BC"]}                quotes only; replaces the list
    {"type":"ping"}
    any message may carry an "id", echoed on its reply.

  server -> client
    ready      after auth: market state, supported timeframes, limits
    snapshot   reply to subscribe: history + live candles + current quote
    update     {"quotes":[...],"candles":[...]}  -- EVERYTHING that changed, in one frame
    status     why there is or is not a price (see diagnose); sent only when it changes
    watching   reply to watch
    error / pong

WHY ONE "update" FRAME. The screen must change together: a quote, its candle and
the next symbol's quote arriving as separate messages redraw the page piecemeal
and look like tearing. Each client has an outbox holding only the LATEST state of
every quote and candle; a sender drains it into one frame at most every
`min_interval`. A burst of 500 ticks becomes one update, and a slow client simply
skips intermediate states instead of building an ever-growing queue.

WHY SNAPSHOTS ARE GATED. Interest is registered BEFORE history is read (so no
tick is missed in between), but updates are held back until the snapshot frame
has been sent. Otherwise an update could overtake the snapshot and the chart
would briefly show an older bar replacing a newer one.

The token travels in the first message, never in the URL: URLs end up in access
logs and browser history.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..auth.sessions import SessionStore
from ..broker.feed import LiveFeed
from ..broker.feedkeys import FeedKeyResolver, clean_exchange, clean_symbol
from ..ingest.livebars import LiveBarRecorder
from .candles import CandleBuilder
from .catchup import TodayCatchup
from .clock import MarketClock
from .service import CandleService
from .timeframes import INTRADAY, TIMEFRAMES, chart_time, is_timeframe

log = logging.getLogger(__name__)

AUTH_TIMEOUT_S = 10
SEND_TIMEOUT_S = 5
MAX_MESSAGE_BYTES = 64 * 1024
CANDLE_EXCHANGES = ("NC", "BC")     # session hours differ elsewhere; candles for MX/RN arrive with the macro step
MAX_HISTORY = 1500
DEFAULT_HISTORY = 300

# WebSocket close codes (4000-4999 are application-defined)
CLOSE_UNAUTHORISED, CLOSE_AUTH_TIMEOUT, CLOSE_TOO_BIG, CLOSE_TOO_SLOW = 4401, 4408, 1009, 1013


class Transport(Protocol):
    async def send(self, text: str) -> None: ...
    async def receive(self) -> str | None: ...        # None when the peer has gone
    async def close(self, code: int = 1000, reason: str = "") -> None: ...


class HubError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


Meta = tuple[str, str]   # (symbol, exchange)


@dataclass(eq=False)
class Client:
    id: str
    transport: Transport
    token: str = ""
    display: str = ""
    watch: dict[str, Meta] = field(default_factory=dict)                   # feed key -> meta (quotes only)
    candle_tfs: dict[str, dict[str, Meta]] = field(default_factory=dict)   # feed key -> {timeframe: meta}
    pending_quotes: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_candles: dict[tuple[str, str, int], dict[str, Any]] = field(default_factory=dict)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    gate: asyncio.Event = field(default_factory=asyncio.Event)              # closed while a snapshot is in flight
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    unresolved: list[str] = field(default_factory=list)
    last_status: tuple[str, str] | None = None
    closed: bool = False

    def __post_init__(self) -> None:
        self.gate.set()

    def keys(self) -> set[str]:
        return set(self.watch) | set(self.candle_tfs)

    def wants_quote(self, key: str) -> bool:
        return key in self.watch or key in self.candle_tfs


def make_quote(symbol: str, exchange: str, row: dict[str, Any]) -> dict[str, Any]:
    ltp, previous = row.get("ltp"), row.get("previousClose")
    change = pct = None
    if isinstance(ltp, (int, float)) and isinstance(previous, (int, float)) and previous:
        change = round(ltp - previous, 4)
        pct = round((ltp - previous) / previous * 100, 4)
    return {"symbol": symbol, "exchange": exchange, "ltp": ltp, "previousClose": previous,
            "change": change, "changePct": pct, "open": row.get("open"), "high": row.get("high"),
            "low": row.get("low"), "volume": row.get("volume"), "asOf": row.get("ltt"),
            "receivedAt": row.get("receivedAt")}


def _dump(frame: dict[str, Any]) -> str:
    return json.dumps(frame, separators=(",", ":"), allow_nan=False, default=str)


class MarketHub:
    def __init__(self, *, feed: LiveFeed, builder: CandleBuilder, service: CandleService,
                 resolver: FeedKeyResolver, clock: MarketClock, sessions: SessionStore,
                 catchup: TodayCatchup | None = None, recorder: LiveBarRecorder | None = None,
                 min_interval: float = 0.1, status_interval: float = 1.0,
                 max_candle_subscriptions: int = 20, max_watch: int = 1000):
        self.feed, self.builder, self.service = feed, builder, service
        self.resolver, self.clock, self.sessions = resolver, clock, sessions
        # Both settable after construction too (main.py builds these once the market store exists,
        # which is after the hub is); a hub with neither just skips them, exactly as if the fetch or
        # the resolve had failed. `recorder`: a chart subscription is also enough to make a symbol's
        # intraday history durable across a restart, with no separate visit to the Data page needed.
        self.catchup = catchup
        self.recorder = recorder
        self.min_interval, self.status_interval = min_interval, status_interval
        self.max_candle_subscriptions, self.max_watch = max_candle_subscriptions, max_watch
        self.clients: dict[str, Client] = {}
        self._interest: dict[str, set[Client]] = {}
        self._meta: dict[str, Meta] = {}
        self._status_task: asyncio.Task | None = None

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._status_task is None or self._status_task.done():
            self._status_task = asyncio.create_task(self._status_loop(), name="market-status")

    async def stop(self) -> None:
        task, self._status_task = self._status_task, None
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for client in list(self.clients.values()):
            await self._close(client, 1001, "server shutting down")

    def stats(self) -> dict[str, Any]:
        return {"clients": len(self.clients), "watchedKeys": len(self._interest),
                "candleKeys": len(self.builder.tracked()), "builder": dict(self.builder.stats)}

    # ------------------------------------------------------------ tick intake

    def on_tick(self, key: str, row: dict[str, Any], source: str) -> None:
        """Registered as a feed listener. Runs on the event loop for every tick,
        so it only builds state and marks outboxes -- no I/O."""
        result = self.builder.on_tick(key, row, source)
        clients = self._interest.get(key)
        meta = self._meta.get(key)
        if not clients or meta is None:
            return
        symbol, exchange = meta
        quote = None
        forming: dict[str, Any] = {}
        changed = result.updated is not None or bool(result.closed)
        for client in clients:
            if client.closed:
                continue
            if client.wants_quote(key):
                quote = quote or make_quote(symbol, exchange, row)
                client.pending_quotes[key] = quote
            if changed:
                for label in client.candle_tfs.get(key, ()):
                    if label not in forming:
                        forming[label] = self.builder.forming(key, label)
                    candle = forming[label]
                    if candle is not None:
                        # Keyed by bar time: the previous bar's final state is not
                        # overwritten when the next bar starts.
                        client.pending_candles[(key, label, chart_time(candle.time))] = {
                            "symbol": symbol, "exchange": exchange, "timeframe": label, **candle.as_dict()}
            client.wake.set()

    # -------------------------------------------------------------- one screen

    async def serve(self, transport: Transport) -> None:
        client = Client(id=uuid.uuid4().hex[:8], transport=transport)
        sender: asyncio.Task | None = None
        try:
            if not await self._authenticate(client):
                return
            self.clients[client.id] = client
            await self._send(client, {"type": "ready", "user": client.display, "market": self.clock.describe(),
                                      "timeframes": list(TIMEFRAMES), "intraday": list(INTRADAY),
                                      "limits": {"candleSubscriptions": self.max_candle_subscriptions,
                                                 "watch": self.max_watch, "history": MAX_HISTORY}})
            sender = asyncio.create_task(self._sender(client), name=f"market-send-{client.id}")
            while not client.closed:
                raw = await client.transport.receive()
                if raw is None:
                    break
                await self._dispatch(client, raw)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("market client %s failed", client.id)
        finally:
            client.closed = True
            # Release the client's subscriptions FIRST and synchronously. If this task
            # is being cancelled (server shutdown, a dropped connection under a
            # cancel scope), every later await raises at once -- so bookkeeping placed
            # after one would never run, leaking the client's feed leases.
            self._drop(client)
            if sender:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    async def _authenticate(self, client: Client) -> bool:
        try:
            raw = await asyncio.wait_for(client.transport.receive(), AUTH_TIMEOUT_S)
        except asyncio.TimeoutError:
            await client.transport.close(CLOSE_AUTH_TIMEOUT, "auth timeout")
            return False
        message = self._parse(raw)
        session = self.sessions.get(message.get("token") if message and message.get("type") == "auth" else None)
        if session is None:
            with_reason = {"type": "error", "code": "unauthorised", "message": "Not signed in"}
            await self._send(client, with_reason)
            await client.transport.close(CLOSE_UNAUTHORISED, "not signed in")
            return False
        client.token, client.display = message["token"], session.display_name
        return True

    @staticmethod
    def _parse(raw: str | None) -> dict[str, Any] | None:
        if raw is None:
            return None
        try:
            message = json.loads(raw)
        except ValueError:
            return None
        return message if isinstance(message, dict) else None

    # --------------------------------------------------------------- dispatch

    async def _dispatch(self, client: Client, raw: str) -> None:
        if len(raw) > MAX_MESSAGE_BYTES:
            await self._close(client, CLOSE_TOO_BIG, "message too large")
            return
        message = self._parse(raw)
        ref = message.get("id") if message else None
        try:
            if message is None:
                raise HubError("Messages must be JSON objects.")
            kind = message.get("type")
            if kind == "ping":
                await self._send(client, {"type": "pong", "id": ref})
            elif kind == "subscribe":
                await self._subscribe(client, message, ref)
            elif kind == "unsubscribe":
                await self._unsubscribe(client, message, ref)
            elif kind == "watch":
                await self._watch(client, message, ref)
            else:
                raise HubError(f"Unknown message type: {str(kind)[:40]!r}")
        except HubError as error:
            await self._send(client, {"type": "error", "id": ref, "message": error.message})
        except Exception:  # noqa: BLE001 - one bad request must not end the connection
            log.exception("market request failed")
            await self._send(client, {"type": "error", "id": ref, "message": "Internal error handling that request."})

    @staticmethod
    def _target(message: dict[str, Any]) -> tuple[str, str]:
        symbol = clean_symbol(message.get("symbol"))
        exchange = clean_exchange(message.get("exchange") or "NC")
        if symbol is None:
            raise HubError("A valid symbol is required.")
        if exchange is None:
            raise HubError("Exchange must be a two-letter code such as NC or BC.")
        return symbol, exchange

    async def _subscribe(self, client: Client, message: dict[str, Any], ref: Any) -> None:
        symbol, exchange = self._target(message)
        label = str(message.get("timeframe") or "1m")
        if not is_timeframe(label):
            raise HubError(f"Unknown timeframe {label!r}. Use one of: {', '.join(TIMEFRAMES)}.")
        if exchange not in CANDLE_EXCHANGES:
            raise HubError(f"Candles are available for {' and '.join(CANDLE_EXCHANGES)}, not {exchange}.")
        try:
            limit = int(message.get("limit", DEFAULT_HISTORY))
        except (TypeError, ValueError):
            raise HubError("limit must be a whole number.") from None
        limit = max(1, min(limit, MAX_HISTORY))

        key = await self.resolver.key_for(symbol, exchange)
        if key is None:
            raise HubError(f"Unknown symbol {symbol} on {exchange}.")
        # Re-subscribing to something already held (to refresh its history) is free;
        # only a NEW chart counts against the limit.
        held = sum(len(tfs) for tfs in client.candle_tfs.values())
        if label not in client.candle_tfs.get(key, {}) and held >= self.max_candle_subscriptions:
            raise HubError(f"At most {self.max_candle_subscriptions} chart subscriptions per connection.")

        client.gate.clear()
        try:
            # Interest first, history second: no tick can fall between the two.
            self._meta[key] = (symbol, exchange)
            client.candle_tfs.setdefault(key, {})[label] = (symbol, exchange)
            self._interest.setdefault(key, set()).add(client)
            self._sync_leases(client)
            if self.recorder is not None:
                try:
                    await self.recorder.add_symbol(symbol)
                except Exception:  # noqa: BLE001 - recording is a bonus; the chart must still get its snapshot
                    log.warning("could not start recording %s", symbol, exc_info=True)
            if self.catchup is not None:
                await self.catchup.ensure(key, exchange, key[len(exchange):])
            found = await self.service.candles(symbol, key, label, limit)
            tick = self.feed.snapshot([key]).get(key)
            await self._send(client, {
                "type": "snapshot", "id": ref, "symbol": symbol, "exchange": exchange, "timeframe": label,
                "candles": [c.as_dict() for c in found.candles], "sources": found.sources, "note": found.note,
                "quote": make_quote(symbol, exchange, tick) if tick else None,
                "market": self.clock.describe()})
        finally:
            client.gate.set()
            client.wake.set()

    async def _unsubscribe(self, client: Client, message: dict[str, Any], ref: Any) -> None:
        symbol, exchange = self._target(message)
        label = message.get("timeframe")
        for key in [k for k, m in self._meta.items() if m == (symbol, exchange) and k in client.candle_tfs]:
            tfs = client.candle_tfs[key]
            for tf in ([label] if label else list(tfs)):
                tfs.pop(tf, None)
            if not tfs:
                del client.candle_tfs[key]
            self._release(client, key)
        self._sync_leases(client)
        await self._send(client, {"type": "unsubscribed", "id": ref, "symbol": symbol, "exchange": exchange,
                                  "timeframe": label})

    async def _watch(self, client: Client, message: dict[str, Any], ref: Any) -> None:
        symbols = message.get("symbols")
        if not isinstance(symbols, list):
            raise HubError("symbols must be a list.")
        if len(symbols) > self.max_watch:
            raise HubError(f"At most {self.max_watch} symbols per watch.")
        exchanges = [e for e in (clean_exchange(x) for x in (message.get("exchanges") or ["NC"])) if e] or ["NC"]

        gate = asyncio.Semaphore(8)   # bounded: a cold BSE list would otherwise queue hundreds of DB lookups

        async def resolve(symbol: str, exchange: str) -> tuple[str, str, str | None]:
            async with gate:
                return symbol, exchange, await self.resolver.key_for(symbol, exchange)

        wanted = [(s, e) for s in dict.fromkeys(clean_symbol(x) for x in symbols) if s for e in exchanges]
        resolved = await asyncio.gather(*(resolve(s, e) for s, e in wanted))
        new_watch: dict[str, Meta] = {}
        unresolved: list[str] = []
        for symbol, exchange, key in resolved:
            if key is None:
                unresolved.append(f"{symbol}:{exchange}")
            else:
                new_watch[key] = (symbol, exchange)

        for key in set(client.watch) - set(new_watch):
            client.watch.pop(key, None)
            self._release(client, key)
        for key, meta in new_watch.items():
            client.watch[key] = meta
            self._meta[key] = meta
            self._interest.setdefault(key, set()).add(client)
        client.unresolved = unresolved
        self._sync_leases(client)

        # Current state straight away, so the screen is not blank until the next tick.
        for key, tick in self.feed.snapshot(list(new_watch)).items():
            symbol, exchange = new_watch[key]
            client.pending_quotes[key] = make_quote(symbol, exchange, tick)
        client.wake.set()
        await self._send(client, {"type": "watching", "id": ref, "count": len(new_watch), "unresolved": unresolved})

    # -------------------------------------------------------------- bookkeeping

    def _release(self, client: Client, key: str) -> None:
        """Drop this client's interest in `key` if nothing of theirs still wants it."""
        if key in client.watch or key in client.candle_tfs:
            return
        clients = self._interest.get(key)
        if clients is not None:
            clients.discard(client)
            if not clients:
                del self._interest[key]
        client.pending_quotes.pop(key, None)
        for pending in [p for p in client.pending_candles if p[0] == key]:
            del client.pending_candles[pending]

    def _sync_leases(self, client: Client) -> None:
        """Each connection is one lease owner; the feed subscribes to the union."""
        self.feed.watch(f"ws:{client.id}", client.keys())

    def _drop(self, client: Client) -> None:
        self.clients.pop(client.id, None)
        for key in list(client.keys()):
            client.watch.pop(key, None)
            client.candle_tfs.pop(key, None)
            self._release(client, key)
        self.feed.watch(f"ws:{client.id}", [])

    # ----------------------------------------------------------------- output

    async def _send(self, client: Client, frame: dict[str, Any]) -> bool:
        if client.closed:
            return False
        try:
            async with client.send_lock:
                await asyncio.wait_for(client.transport.send(_dump(frame)), SEND_TIMEOUT_S)
            return True
        except Exception:  # noqa: BLE001 - a dead or stalled peer is just gone
            # Marking it closed is not enough: a STALLED peer is still connected, so
            # without closing the transport its serve loop would wait for ever,
            # holding its subscriptions. Closing unblocks that loop and lets it clean up.
            await self._close(client, CLOSE_TOO_SLOW, "client too slow")
            return False

    async def _close(self, client: Client, code: int, reason: str) -> None:
        client.closed = True
        try:
            # Bounded: closing a wedged connection must not itself wedge the hub.
            await asyncio.wait_for(client.transport.close(code, reason), SEND_TIMEOUT_S)
        except Exception:  # noqa: BLE001
            pass

    async def _sender(self, client: Client) -> None:
        while not client.closed:
            await client.wake.wait()
            client.wake.clear()
            await client.gate.wait()
            if not client.pending_quotes and not client.pending_candles:
                continue
            if self.sessions.get(client.token) is None:
                await self._send(client, {"type": "error", "code": "session_expired",
                                          "message": "Your session ended. Sign in again."})
                await self._close(client, CLOSE_UNAUTHORISED, "session expired")
                return
            quotes, client.pending_quotes = list(client.pending_quotes.values()), {}
            candles, client.pending_candles = list(client.pending_candles.values()), {}
            await self._send(client, {"type": "update", "serverTime": int(time.time() * 1000),
                                      "quotes": quotes, "candles": candles})
            await asyncio.sleep(self.min_interval)     # cap the frame rate; ticks meanwhile conflate

    # ----------------------------------------------------------------- status

    def diagnose(self, client: Client) -> tuple[str, str]:
        """WHY there is or is not a price -- four different silences that would
        otherwise look identical, each needing a different fix."""
        keys = client.keys()
        if not keys:
            if client.unresolved:
                return "no_instruments", f"Could not resolve scrip codes for: {', '.join(client.unresolved[:5])}."
            return "idle", "Nothing is being watched."
        if not (self.feed.primary.usable or self.feed.secondary.usable):
            return "no_broker_session", "Connect the Sharekhan session to receive live prices."
        status = self.feed.status()
        if not status["connected"]:
            return "feed_down", str(status["error"] or "Feed not connected.")
        if not self.clock.use_live_data():
            return "market_closed", "The market is closed. Showing the last known prices."
        if self.feed.snapshot(keys):
            return "live", "Live market data."
        if status["ticksReceived"] == 0:
            return "no_ticks", "Connected, but no ticks have arrived. The subscription may not have been accepted."
        if status["keyedTicks"] == 0:
            return "ticks_unmatched", (f"{status['ticksReceived']} ticks received but none could be matched to an "
                                       "instrument; the tick identifier fields may have changed.")
        return "waiting", "Subscribed; waiting for the first tick."

    async def _status_loop(self) -> None:
        while True:
            try:
                await self.clock.refresh_holidays()
                for client in list(self.clients.values()):
                    state = self.diagnose(client)
                    if state != client.last_status:
                        client.last_status = state
                        await self._send(client, {"type": "status", "state": state[0], "detail": state[1],
                                                  "market": self.clock.describe()})
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("status loop error")
            await asyncio.sleep(self.status_interval)
