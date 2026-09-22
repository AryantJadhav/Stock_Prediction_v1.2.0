"""Live tick feed from Sharekhan's WebSocket.

Protocol (from the vendor SDK and the flow that ran in production):

    connect   wss://stream.sharekhan.com/skstream/api/stream?ACCESS_TOKEN=<token>
    on open   {"action":"subscribe","key":["feed"],"value":[""]}
    subscribe {"action":"feed","key":["ltp"],"value":["NC22,NC1594,BC500325"]}
    drop      {"action":"unsubscribe","key":["feed"],"value":["NC22,NC1594"]}

Instruments are addressed as exchange code + scrip code, so one socket carries
every segment; reaching BSE needs no second key. A second session exists only to
split subscription slots (~1000 per key).

What this does that the vendor SDK does not:
  * reconnects with backoff and RE-SUBSCRIBES on every reconnect (the SDK's
    resubscribe hook is an empty stub, so a dropped socket stays silent);
  * follows a changed access token (they change daily) by reconnecting;
  * knows the difference between "the server refused the token" and "the network
    dropped", because Sharekhan refuses a bad token by answering the upgrade with
    HTTP 200 -- and retrying that in a tight loop would hammer the server;
  * verifies TLS (the SDK turns certificate checking off).

Subscriptions are LEASED. There are several independent callers (the browser
socket, the quotes screen, the bar aggregator) and each knows only its own
instruments. If watch() replaced the whole subscription list, every call would
cancel the other callers' instruments and delete their cached ticks -- ticks
arrived, were stored, and were wiped before anything read them. Each owner
declares only its own set; the broker is reconciled against the UNION.

Ticks live in memory only.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from .router import Assignment, Lane, assign
from .session import BrokerSession
from .tick import normalise, unwrap

log = logging.getLogger(__name__)

STREAM_URL = "wss://stream.sharekhan.com/skstream/api/stream"
CHUNK = 200            # keys per subscribe message; a 1000-key message is ~8 KB in one frame
SAMPLE_LIMIT = 8
STABLE_AFTER_S = 5.0   # a connection that lived this long resets the backoff


def _chunks(items: list[str], size: int = CHUNK) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


class FeedConnection:
    """One WebSocket for one broker session."""

    def __init__(self, name: str, session: BrokerSession, *, url: str = STREAM_URL,
                 backoff: tuple[float, ...] = (1, 2, 4, 8, 15, 30), rejected_backoff: float = 60.0,
                 ping_interval: float = 30.0, ping_timeout: float = 20.0, open_timeout: float = 15.0):
        self.name = name
        self.session = session
        self._url = url
        self._backoff = backoff
        self._rejected_backoff = rejected_backoff
        self._ping = (ping_interval, ping_timeout, open_timeout)

        self.wanted: set[str] = set()
        self.subscribed: set[str] = set()
        self.ticks: dict[str, dict[str, Any]] = {}
        self.ticks_received = 0
        self.bad_frames = 0
        self.connected_at: datetime | None = None
        self.last_error: str | None = None
        self.samples: list[dict[str, Any]] = []
        # Called for every keyed tick as (feed key, row, source). `source` names the
        # connection AND its epoch ("primary:3"): it changes on every reconnect, which
        # tells a listener that the next tick is a snapshot, not a new trade.
        self.listeners: list[Callable[[str, dict[str, Any], str], None]] = []
        self.epoch = 0

        self._ws = None
        self._task: asyncio.Task | None = None
        self._wake = asyncio.Event()   # wanted set or token may have changed
        self._kick = asyncio.Event()   # token changed: cut any backoff short

    # ---------------------------------------------------------------- control

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name=f"feed-{self.name}")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._ws = None
        self.subscribed.clear()
        self.ticks.clear()

    def set_wanted(self, keys: Iterable[str]) -> None:
        self.wanted = {k.strip().upper() for k in keys if k and k.strip()}
        self._wake.set()

    def token_changed(self) -> None:
        """The session's token changed (new login, restore, expiry)."""
        self._wake.set()
        self._kick.set()

    # ------------------------------------------------------------------- loop

    def _ready_token(self) -> str | None:
        return self.session.access_token if (self.wanted and self.session.usable) else None

    async def _wait_until_ready(self) -> str:
        while True:
            self._wake.clear()
            token = self._ready_token()
            if token:
                return token
            await self._wake.wait()

    async def _run(self) -> None:
        failures = 0
        while True:
            token = await self._wait_until_ready()
            self._kick.clear()
            opened = time.monotonic()
            delay: float | None = None
            try:
                reason = await self._session(token)
                if reason == "server_closed":
                    self.last_error = "The live feed was closed by Sharekhan; reconnecting."
                    delay = self._delay(failures)
                    failures += 1
                elif time.monotonic() - opened >= STABLE_AFTER_S:
                    failures = 0
            except asyncio.CancelledError:
                raise
            except InvalidStatus as error:
                # How Sharekhan refuses a bad token: the upgrade is answered with a
                # plain HTTP response (observed: 200). Not worth retrying quickly.
                code = getattr(error.response, "status_code", "?")
                self.last_error = (f"Sharekhan refused the live-feed connection (HTTP {code}). The access "
                                   "token is probably expired or invalid -- reconnect the broker session.")
                delay = self._rejected_backoff
            except (ConnectionClosed, OSError, asyncio.TimeoutError) as error:
                self.last_error = self._scrub(f"Live feed disconnected: {type(error).__name__}: {error}", token)
                delay = self._delay(failures)
                failures += 1
            except Exception as error:  # noqa: BLE001 - the loop must survive anything
                log.exception("Live feed %s failed unexpectedly", self.name)
                self.last_error = self._scrub(f"Live feed error: {type(error).__name__}: {error}", token)
                delay = self._delay(failures)
                failures += 1
            finally:
                self._ws = None
                self.connected_at = None

            if delay:
                try:
                    await asyncio.wait_for(self._kick.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass

    def _delay(self, failures: int) -> float:
        return self._backoff[min(failures, len(self._backoff) - 1)]

    @staticmethod
    def _scrub(text: str, token: str) -> str:
        """The token rides in the URL, so make sure no error text can carry it out."""
        return text.replace(token, "***") if token else text

    async def _session(self, token: str) -> str:
        """One connection's life. Returns why it ended: idle, token_changed, server_closed."""
        ping_interval, ping_timeout, open_timeout = self._ping
        async with ws_connect(f"{self._url}?ACCESS_TOKEN={token}", ping_interval=ping_interval,
                              ping_timeout=ping_timeout, open_timeout=open_timeout, max_size=None) as ws:
            self._ws = ws
            self.epoch += 1
            self.connected_at = datetime.now(timezone.utc)
            self.last_error = None
            # A new socket starts with nothing subscribed; the leases are still valid.
            self.subscribed.clear()
            await ws.send(json.dumps({"action": "subscribe", "key": ["feed"], "value": [""]}))

            reader = asyncio.create_task(self._read(ws))
            syncer = asyncio.create_task(self._sync_loop(ws, token))
            try:
                done, _ = await asyncio.wait({reader, syncer}, return_when=asyncio.FIRST_COMPLETED)
                for finished in done:
                    finished.result()                 # surfaces ConnectionClosed, send errors...
                return "server_closed" if reader in done else syncer.result()
            finally:
                for pending in (reader, syncer):
                    pending.cancel()
                await asyncio.gather(reader, syncer, return_exceptions=True)

    async def _sync_loop(self, ws, token: str) -> str:
        while True:
            # Clear BEFORE reading state: a change arriving mid-sync sets the flag
            # again and is handled on the next pass instead of being lost.
            self._wake.clear()
            if self.session.access_token != token or not self.session.usable:
                return "token_changed"
            if not self.wanted:
                return "idle"
            await self._sync(ws)
            await self._wake.wait()

    async def _sync(self, ws) -> None:
        drop = sorted(self.subscribed - self.wanted)
        add = sorted(self.wanted - self.subscribed)
        for chunk in _chunks(drop):
            await ws.send(json.dumps({"action": "unsubscribe", "key": ["feed"], "value": [",".join(chunk)]}))
            self.subscribed.difference_update(chunk)
            for key in chunk:
                self.ticks.pop(key, None)
        for chunk in _chunks(add):
            await ws.send(json.dumps({"action": "feed", "key": ["ltp"], "value": [",".join(chunk)]}))
            self.subscribed.update(chunk)

    async def _read(self, ws) -> None:
        async for raw in ws:
            self._on_frame(raw)

    def _on_frame(self, raw: str | bytes) -> None:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        if raw.strip().lower() == "pong":
            return
        try:
            message = json.loads(raw)
        except ValueError:
            self.bad_frames += 1
            return
        now = datetime.now(timezone.utc)
        for tick in unwrap(message):
            self.ticks_received += 1
            if len(self.samples) < SAMPLE_LIMIT:
                self.samples.append(tick)
            keyed = normalise(tick, now)
            if keyed is not None:
                self.ticks[keyed[0]] = keyed[1]
                self._notify(keyed[0], keyed[1])

    def _notify(self, key: str, row: dict[str, Any]) -> None:
        source = f"{self.name}:{self.epoch}"
        for listener in self.listeners:
            try:
                listener(key, row, source)
            except Exception:  # noqa: BLE001 - a listener must never break the reader
                log.exception("tick listener failed for %s", key)

    def status(self) -> dict[str, Any]:
        return {"connected": self.connected,
                "connectedAt": self.connected_at.isoformat() if self.connected_at else None,
                "wanted": len(self.wanted), "subscribed": len(self.subscribed),
                "streaming": len(self.ticks), "ticksReceived": self.ticks_received,
                "badFrames": self.bad_frames, "error": self.last_error}


class LiveFeed:
    """Leases, routing between the two sessions, and snapshots."""

    def __init__(self, primary: BrokerSession, secondary: BrokerSession, **timing: Any):
        self.primary, self.secondary = primary, secondary
        self.lanes = {Lane.PRIMARY: FeedConnection("primary", primary, **timing),
                      Lane.SECONDARY: FeedConnection("secondary", secondary, **timing)}
        self._leases: dict[str, set[str]] = {}
        self.assignment = Assignment()

    def add_listener(self, listener: Callable[[str, dict[str, Any], str], None]) -> None:
        for lane in self.lanes.values():
            lane.listeners.append(listener)

    def start(self) -> None:
        for lane in self.lanes.values():
            lane.start()

    async def stop(self) -> None:
        for lane in self.lanes.values():
            await lane.stop()
        self._leases.clear()

    # ----------------------------------------------------------------- leases

    def watch(self, owner: str, feed_keys: Iterable[str] | None) -> None:
        """Declare the instruments ONE caller needs, replacing that owner's
        previous list and nothing else. An instrument stays subscribed for as
        long as any owner still wants it."""
        mine = {k.strip().upper() for k in (feed_keys or []) if k and k.strip()}
        if mine:
            self._leases[owner] = mine
        else:
            self._leases.pop(owner, None)
        self.reconcile()

    def wanted(self) -> list[str]:
        union: set[str] = set()
        for keys in self._leases.values():
            union |= keys
        return sorted(union)

    def reconcile(self) -> None:
        """Route the union of leases to the sessions that can carry it."""
        self.assignment = assign(self.wanted(), self.primary.usable, self.secondary.usable)
        self.lanes[Lane.PRIMARY].set_wanted(self.assignment.primary)
        self.lanes[Lane.SECONDARY].set_wanted(self.assignment.secondary)

    def session_changed(self) -> None:
        """Call after a broker session connects, restores or is cleared."""
        self.reconcile()
        for lane in self.lanes.values():
            lane.token_changed()

    # ------------------------------------------------------------------ reads

    def snapshot(self, feed_keys: Iterable[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key in feed_keys:
            k = (key or "").strip().upper()
            for lane in self.lanes.values():
                tick = lane.ticks.get(k)
                if tick is not None:
                    out[k] = tick
                    break
        return out

    def status(self) -> dict[str, Any]:
        lanes = {lane.value: conn.status() for lane, conn in self.lanes.items()}
        errors = [c["error"] for c in lanes.values() if c["error"]]
        first_sample = next((c.samples[0] for c in self.lanes.values() if c.samples), None)
        return {
            "connected": any(c["connected"] for c in lanes.values()),
            "subscribed": sum(c["subscribed"] for c in lanes.values()),
            "streaming": sum(c["streaming"] for c in lanes.values()),
            "ticksReceived": sum(c["ticksReceived"] for c in lanes.values()),
            "keyedTicks": sum(c["streaming"] for c in lanes.values()),
            "leases": {owner: len(keys) for owner, keys in self._leases.items()},
            "routing": self.assignment.summary(),
            "lanes": lanes,
            "sampleTick": first_sample,
            "error": errors[0] if errors else None,
        }
