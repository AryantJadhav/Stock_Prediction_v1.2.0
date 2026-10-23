"""The market hub: auth, subscriptions, snapshots, conflated updates, status.

Ticks enter exactly as in production -- as a raw Sharekhan frame handed to a feed
lane -- so the whole path (normalise -> listener -> candle builder -> hub -> screen)
is exercised, using the real captured ticks where realistic.
"""
import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import app.market.hub as hub_module
from app.auth.sessions import SessionStore
from app.broker.feed import LiveFeed
from app.broker.router import Lane
from app.broker.session import BrokerSession
from app.market.candles import CandleBuilder
from app.market.clock import MarketClock
from app.market.hub import Client, MarketHub
from app.market.service import CandleService

TICKS = json.loads((Path(__file__).parent / "fixtures" / "live_ticks.json").read_text())
NOW = datetime(2026, 9, 9, 14, 5, 30)            # the real ticks are stamped 09/09/2026 14:05:1x


def stamp(moment: datetime) -> str:
    return moment.strftime("%d/%m/%Y %H:%M:%S")


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class FakeTransport:
    def __init__(self):
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.frames: list[dict] = []
        self.closed: tuple | None = None
        self.block_sends: asyncio.Event | None = None

    async def send(self, text: str) -> None:
        if self.closed:
            raise ConnectionError("closed")
        if self.block_sends is not None:
            await self.block_sends.wait()
        self.frames.append(json.loads(text))

    async def receive(self):
        return await self.inbox.get()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)
        self.inbox.put_nowait(None)

    def push(self, message) -> None:
        """None means the peer disconnected (NOT the JSON string "null")."""
        if message is None or isinstance(message, str):
            self.inbox.put_nowait(message)
        else:
            self.inbox.put_nowait(json.dumps(message))


class FakeResolver:
    MAP = {("RELIANCE", "NC"): "NC2885", ("TCS", "NC"): "NC11536", ("RELIANCE", "BC"): "BC500325",
           ("HDFCBANK", "NC"): "NC1333"}

    async def key_for(self, symbol, exchange):
        return self.MAP.get((symbol, exchange))


class FakeHistory:
    def __init__(self):
        self.calls = []
        self.stored = []
        self.gate: asyncio.Event | None = None

    async def candles(self, symbol, label, limit, before=None):
        self.calls.append((symbol, label, limit))
        if self.gate is not None:
            await self.gate.wait()
        return list(self.stored), None if self.stored else f"No stored history for {symbol}."


class FakeCatchup:
    """Records what it was asked to backfill; `preload_with` optionally seeds the builder itself, as
    a real fetch would, so its effect on the very next snapshot can be checked."""

    def __init__(self, builder: CandleBuilder | None = None, preload_with=None):
        self.calls: list[tuple[str, str, str]] = []
        self._builder, self._preload_with = builder, preload_with

    async def ensure(self, key, exchange, scrip):
        self.calls.append((key, exchange, scrip))
        if self._builder is not None and self._preload_with is not None:
            self._builder.preload(key, self._preload_with)


class FakeRecorder:
    """Records which symbols a chart subscription asked it to start recording."""

    def __init__(self):
        self.added: list[str] = []

    async def add_symbol(self, symbol):
        self.added.append(symbol)


@dataclass
class Env:
    hub: MarketHub
    feed: LiveFeed
    builder: CandleBuilder
    clock: Clock
    sessions: SessionStore
    history: FakeHistory
    token: str
    screens: list = field(default_factory=list)

    def tick(self, scrip, price, qty, when, exchange="NC", close=100.0, lane=Lane.PRIMARY, **extra):
        """A raw Sharekhan frame, as the socket reader would receive it."""
        body = {"exchangeCode": exchange, "scripCode": scrip, "ltp": price, "close": close, "qty": qty,
                "ltt": stamp(when), **extra}
        self.feed.lanes[lane]._on_frame(json.dumps({"data": body, "message": "feed", "status": 100}))


class Screen:
    def __init__(self, transport: FakeTransport, task: asyncio.Task):
        self.tr, self.task = transport, task

    def send(self, message) -> None:
        self.tr.push(message)

    def of(self, kind):
        return [f for f in self.tr.frames if f.get("type") == kind]

    async def until(self, predicate, timeout=2.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            for frame in self.tr.frames:
                if predicate(frame):
                    return frame
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(f"no matching frame; got {[f.get('type') for f in self.tr.frames]}")
            await asyncio.sleep(0.005)

    async def frame(self, kind, **match):
        return await self.until(lambda f: f.get("type") == kind and all(f.get(k) == v for k, v in match.items()))

    async def quiet(self, seconds=0.06):
        """Wait, then assert nothing new arrived."""
        before = len(self.tr.frames)
        await asyncio.sleep(seconds)
        return self.tr.frames[before:]

    async def leave(self):
        self.tr.push(None)
        await asyncio.wait_for(self.task, 2)


@pytest.fixture
async def env(monkeypatch):
    clock = Clock(NOW)
    sessions = SessionStore(3600)
    builder = CandleBuilder(clock)
    history = FakeHistory()
    feed = LiveFeed(BrokerSession("primary"), BrokerSession("secondary"), url="ws://127.0.0.1:1")
    hub = MarketHub(feed=feed, builder=builder, service=CandleService(builder, history), resolver=FakeResolver(),
                    clock=MarketClock(clock), sessions=sessions, min_interval=0.01, status_interval=0.02)
    feed.add_listener(hub.on_tick)
    e = Env(hub, feed, builder, clock, sessions, history, sessions.issue("user_1", "Asha"))
    yield e
    for screen in e.screens:
        if not screen.task.done():
            screen.tr.push(None)
    await asyncio.gather(*(s.task for s in e.screens), return_exceptions=True)
    await hub.stop()


async def connect(env: Env, *, auth: bool = True) -> Screen:
    transport = FakeTransport()
    screen = Screen(transport, asyncio.create_task(env.hub.serve(transport)))
    env.screens.append(screen)
    if auth:
        screen.send({"type": "auth", "token": env.token})
        await screen.frame("ready")
    return screen


# ================================================================== auth

async def test_the_first_message_must_authenticate(env):
    screen = await connect(env, auth=False)
    screen.send({"type": "subscribe", "symbol": "RELIANCE"})
    await asyncio.wait_for(screen.task, 2)
    assert screen.of("error")[0]["code"] == "unauthorised" and screen.tr.closed[0] == 4401
    assert env.hub.clients == {} and env.feed.wanted() == []


@pytest.mark.parametrize("first", ["not json", "[1,2]", '{"type":"auth"}', '{"type":"auth","token":"nope"}',
                                   '{"type":"auth","token":5}'])
async def test_bad_credentials_are_refused(env, first):
    screen = await connect(env, auth=False)
    screen.send(first)
    await asyncio.wait_for(screen.task, 2)
    assert screen.tr.closed[0] == 4401 and not screen.of("ready")


async def test_a_silent_client_is_dropped(env, monkeypatch):
    monkeypatch.setattr(hub_module, "AUTH_TIMEOUT_S", 0.05)
    screen = await connect(env, auth=False)
    await asyncio.wait_for(screen.task, 2)
    assert screen.tr.closed[0] == 4408


async def test_ready_describes_the_market_and_the_limits(env):
    screen = await connect(env)
    ready = screen.of("ready")[0]
    assert ready["user"] == "Asha" and ready["market"]["state"] == "OPEN"
    assert ready["timeframes"] == ["1m", "3m", "5m", "15m", "30m", "45m", "1h", "1d"]
    assert ready["limits"]["history"] == 1500 and env.token not in json.dumps(screen.tr.frames)


async def test_a_session_that_expires_mid_connection_is_told_and_closed(env):
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE"]})
    await screen.frame("watching")
    env.sessions.revoke(env.token)
    env.tick(2885, 101.0, 5000, NOW)
    await asyncio.wait_for(screen.task, 2)
    assert screen.of("error")[-1]["code"] == "session_expired" and screen.tr.closed[0] == 4401


# ============================================================== subscribe

async def test_subscribe_returns_stored_and_live_history_and_the_current_quote(env):
    from app.market.candles import Candle
    env.history.stored = [Candle(datetime(2026, 9, 8, 15, 29), 99, 100, 98, 99.5, 1234, 1)]
    for t in TICKS:                                     # the real snapshot, delivered to the feed
        env.feed.lanes[Lane.PRIMARY]._on_frame(json.dumps({"data": t, "message": "feed"}))
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": "s1", "symbol": "reliance", "exchange": "nc", "timeframe": "1m"})
    snap = await screen.frame("snapshot", id="s1")
    assert (snap["symbol"], snap["exchange"], snap["timeframe"]) == ("RELIANCE", "NC", "1m")
    real = next(t for t in TICKS if t["scripCode"] == 2885)
    assert snap["quote"]["ltp"] == real["ltp"] and snap["quote"]["previousClose"] == real["close"]
    assert snap["quote"]["changePct"] == pytest.approx(real["perChange"], abs=0.01)
    times = [c["iso"] for c in snap["candles"]]
    assert times == ["2026-09-08T15:29", "2026-09-09T14:05"] and snap["sources"] == {"database": 1, "live": 1}
    assert env.feed.wanted() == ["NC2885"] and snap["market"]["state"] == "OPEN"


async def test_subscribe_with_no_history_says_so(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "TCS", "timeframe": "5m"})
    snap = await screen.frame("snapshot")
    assert snap["candles"] == [] and snap["note"] == "No stored history for TCS." and snap["quote"] is None


# ---------------------------------------------------------------- today catch-up

async def test_subscribe_asks_the_catchup_to_fill_todays_gap_before_building_the_snapshot(env):
    env.hub.catchup = catchup = FakeCatchup()
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "reliance", "exchange": "nc", "timeframe": "1m"})
    await screen.frame("snapshot")
    assert catchup.calls == [("NC2885", "NC", "2885")]


async def test_a_catchup_that_fills_the_builder_shows_up_in_the_very_first_snapshot(env):
    from app.market.candles import Candle
    filled = [Candle(datetime(2026, 9, 9, 9, 15), 100, 101, 99, 100.5, 500, 4)]
    env.hub.catchup = FakeCatchup(env.builder, preload_with=filled)
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    snap = await screen.frame("snapshot")
    assert [c["iso"] for c in snap["candles"]] == ["2026-09-09T09:15"] and snap["sources"]["live"] == 1


async def test_no_catchup_configured_behaves_exactly_as_before(env):
    assert env.hub.catchup is None      # the default; nothing above changes without opting in
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "TCS", "timeframe": "5m"})
    snap = await screen.frame("snapshot")
    assert snap["candles"] == []


# ----------------------------------------------------------------- recording

async def test_subscribing_to_a_chart_also_starts_recording_it(env):
    env.hub.recorder = recorder = FakeRecorder()
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "reliance", "exchange": "nc", "timeframe": "1m"})
    await screen.frame("snapshot")
    assert recorder.added == ["RELIANCE"]


async def test_a_recorder_that_fails_never_stops_the_chart_getting_its_snapshot(env):
    class Broken:
        async def add_symbol(self, symbol):
            raise RuntimeError("recorder exploded")

    env.hub.recorder = Broken()
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": 1, "symbol": "RELIANCE", "timeframe": "1m"})
    snap = await screen.frame("snapshot", id=1)
    assert snap["symbol"] == "RELIANCE"


async def test_re_subscribing_to_a_refreshed_chart_asks_again_the_recorder_itself_is_idempotent(env):
    env.hub.recorder = recorder = FakeRecorder()
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": "a", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot", id="a")
    screen.send({"type": "subscribe", "id": "b", "symbol": "RELIANCE", "timeframe": "5m"})
    await screen.frame("snapshot", id="b")
    assert recorder.added == ["RELIANCE", "RELIANCE"]


async def test_no_recorder_configured_behaves_exactly_as_before(env):
    assert env.hub.recorder is None
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot")   # must not raise


@pytest.mark.parametrize("message,phrase", [
    ({"symbol": "NOPE"}, "Unknown symbol NOPE"),
    ({"symbol": "RELIANCE", "timeframe": "2m"}, "Unknown timeframe"),
    ({"symbol": "RELIANCE", "exchange": "MX"}, "Candles are available for NC and BC"),
    ({"symbol": "RELIANCE", "exchange": "N1"}, "Exchange must be"),
    ({"symbol": "bad symbol!"}, "valid symbol"),
    ({}, "valid symbol"),
    ({"symbol": "RELIANCE", "limit": "many"}, "whole number"),
])
async def test_bad_subscriptions_are_refused_with_a_reason_and_the_connection_survives(env, message, phrase):
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": 7, **message})
    error = await screen.frame("error", id=7)
    assert phrase in error["message"] and env.feed.wanted() == []
    screen.send({"type": "ping", "id": 8})
    assert (await screen.frame("pong", id=8))["type"] == "pong"          # still connected


async def test_history_limit_is_clamped(env):
    screen = await connect(env)
    for limit, expected in ((0, 1), (-5, 1), (99999, 1500), (250, 250)):
        screen.send({"type": "subscribe", "symbol": "RELIANCE", "limit": limit})
        await asyncio.sleep(0.02)
    await screen.until(lambda f: f.get("type") == "snapshot")
    await asyncio.sleep(0.05)
    assert [c[2] for c in env.history.calls] == [1, 1, 1500, 250]


async def test_resubscribing_does_not_count_against_the_chart_limit_but_new_charts_do(env):
    env.hub.max_candle_subscriptions = 2
    screen = await connect(env)
    for label in ("1m", "5m", "1m", "5m"):                               # same two charts, repeatedly
        screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": label})
    await asyncio.sleep(0.1)
    assert len(screen.of("snapshot")) == 4 and not screen.of("error")
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "15m"})
    assert "At most 2 chart subscriptions" in (await screen.frame("error"))["message"]


# ================================================================ updates

async def test_a_tick_produces_one_frame_carrying_the_quote_and_the_candle(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot")
    env.tick(2885, 2900.0, 1000, NOW - timedelta(seconds=5))            # baseline
    env.tick(2885, 2905.5, 1400, NOW - timedelta(seconds=4))
    update = await screen.until(lambda f: f.get("type") == "update" and f["quotes"]
                                and f["quotes"][0]["ltp"] == 2905.5)
    (quote,) = update["quotes"]
    (candle,) = update["candles"]
    assert quote["symbol"] == "RELIANCE" and quote["change"] == 2805.5 and quote["previousClose"] == 100.0
    assert (candle["symbol"], candle["timeframe"], candle["iso"]) == ("RELIANCE", "1m", "2026-09-09T14:05")
    assert (candle["open"], candle["high"], candle["close"], candle["volume"]) == (2900.0, 2905.5, 2905.5, 400)
    assert update["serverTime"] > 0


async def test_a_burst_of_ticks_conflates_into_one_frame_with_the_latest_state(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot")
    env.tick(2885, 2900.0, 1000, NOW - timedelta(seconds=8))
    await screen.until(lambda f: f.get("type") == "update")
    before = len(screen.of("update"))
    for i in range(500):                                                # no awaits: one event-loop turn
        env.tick(2885, 2900.0 + i * 0.05, 1000 + i + 1, NOW - timedelta(seconds=6))
    await asyncio.sleep(0.15)
    frames = screen.of("update")[before:]
    assert len(frames) <= 2, f"500 ticks must not become 500 frames (got {len(frames)})"
    last = frames[-1]
    assert last["quotes"][0]["ltp"] == pytest.approx(2900.0 + 499 * 0.05)
    assert last["candles"][-1]["close"] == pytest.approx(2900.0 + 499 * 0.05) and last["candles"][-1]["volume"] == 500


async def test_everything_that_changed_arrives_in_the_same_frame(env):
    """The screen must change together, not piecemeal."""
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE", "TCS", "HDFCBANK"]})
    await screen.frame("watching")
    for scrip in (2885, 11536, 1333):
        env.tick(scrip, 100.0, 100, NOW - timedelta(seconds=9))
    await screen.quiet(0.05)
    before = len(screen.of("update"))
    for scrip in (2885, 11536, 1333):
        env.tick(scrip, 101.0, 200, NOW - timedelta(seconds=5))
    update = await screen.until(lambda f: f.get("type") == "update" and len(f["quotes"]) == 3
                                and all(q["ltp"] == 101.0 for q in f["quotes"]))
    assert {q["symbol"] for q in update["quotes"]} == {"RELIANCE", "TCS", "HDFCBANK"}
    assert len(screen.of("update")) - before == 1


async def test_a_bar_that_rolls_over_inside_a_conflated_batch_delivers_both_bars(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot")
    base = datetime(2026, 9, 9, 14, 5)
    env.clock.now = base + timedelta(seconds=70)
    env.tick(2885, 100.0, 1000, base + timedelta(seconds=10))
    env.tick(2885, 103.0, 1100, base + timedelta(seconds=50))
    env.tick(2885, 104.0, 1150, base + timedelta(seconds=65))           # the next minute
    update = await screen.until(lambda f: f.get("type") == "update" and len(f["candles"]) == 2)
    old, new = sorted(update["candles"], key=lambda c: c["time"])
    assert (old["iso"], old["close"], old["volume"]) == ("2026-09-09T14:05", 103.0, 100)
    assert (new["iso"], new["open"]) == ("2026-09-09T14:06", 104.0)


async def test_higher_timeframes_are_aggregated_from_the_minute_bars(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "5m"})
    await screen.frame("snapshot")
    base = datetime(2026, 9, 9, 14, 0)
    env.clock.now = base + timedelta(seconds=15)                       # the baseline must be fresh (a stale one is refused)
    env.tick(2885, 100.0, 1000, base + timedelta(seconds=10))
    env.clock.now = base + timedelta(minutes=4, seconds=50)
    env.tick(2885, 105.0, 1100, base + timedelta(minutes=1, seconds=10))
    env.tick(2885, 95.0, 1200, base + timedelta(minutes=2, seconds=10))
    env.tick(2885, 101.0, 1350, base + timedelta(minutes=4, seconds=10))
    update = await screen.until(lambda f: f.get("type") == "update" and f["candles"]
                                and f["candles"][-1]["close"] == 101.0)
    (candle,) = [c for c in update["candles"] if c["timeframe"] == "5m"]
    assert candle["iso"] == "2026-09-09T14:00"                          # 5m bars anchored at the session open
    assert (candle["open"], candle["high"], candle["low"], candle["close"], candle["volume"]) == (
        100.0, 105.0, 95.0, 101.0, 350)


async def test_one_instrument_on_two_timeframes_updates_both(env):
    screen = await connect(env)
    for label in ("1m", "15m"):
        screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": label})
    await screen.until(lambda f: f.get("type") == "snapshot" and f["timeframe"] == "15m")
    env.clock.now = datetime(2026, 9, 9, 14, 6, 0)
    env.tick(2885, 100.0, 1000, datetime(2026, 9, 9, 14, 5, 40))
    env.tick(2885, 101.0, 1100, datetime(2026, 9, 9, 14, 5, 50))
    update = await screen.until(lambda f: f.get("type") == "update" and {c["timeframe"] for c in f["candles"]} == {"1m", "15m"})
    assert {c["timeframe"]: c["iso"] for c in update["candles"]} == {"1m": "2026-09-09T14:05", "15m": "2026-09-09T14:00"}


async def test_no_updates_for_instruments_nobody_watches(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE"})
    await screen.frame("snapshot")
    env.tick(11536, 50.0, 100, NOW - timedelta(seconds=5))              # TCS: not watched
    env.tick(11536, 51.0, 200, NOW - timedelta(seconds=4))
    assert await screen.quiet() == []
    assert env.builder.forming("NC11536", "1m") is not None, "but candles are still built for anything subscribed"


# ---------------------------------------------------------- snapshot gating

async def test_updates_never_overtake_the_snapshot(env):
    """A tick arriving while history loads must not reach the chart before the snapshot."""
    env.history.gate = asyncio.Event()
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": "g", "symbol": "RELIANCE", "timeframe": "1m"})
    await asyncio.sleep(0.03)                                           # history read is now blocked
    env.tick(2885, 100.0, 1000, NOW - timedelta(seconds=9))
    env.tick(2885, 102.0, 1100, NOW - timedelta(seconds=5))
    assert await screen.quiet(0.06) == [], "nothing may be sent while the snapshot is in flight"
    env.history.gate.set()
    await screen.frame("snapshot", id="g")
    update = await screen.until(lambda f: f.get("type") == "update")
    order = [f["type"] for f in screen.tr.frames if f["type"] in ("snapshot", "update")]
    assert order[0] == "snapshot" and update["quotes"][0]["ltp"] == 102.0


# ================================================================== watch

async def test_watch_streams_quotes_for_many_symbols_and_reports_unresolved(env):
    screen = await connect(env)
    screen.send({"type": "watch", "id": "w", "symbols": ["reliance", "TCS", "NOPE", "RELIANCE"], "exchanges": ["NC"]})
    reply = await screen.frame("watching", id="w")
    assert reply["count"] == 2 and reply["unresolved"] == ["NOPE:NC"]
    assert env.feed.wanted() == ["NC11536", "NC2885"]
    env.tick(2885, 100.0, 10, NOW - timedelta(seconds=5))
    update = await screen.until(lambda f: f.get("type") == "update" and f["quotes"])
    assert update["quotes"][0]["symbol"] == "RELIANCE" and update["candles"] == [], "quotes only: no candles unless asked"


async def test_watch_sends_the_current_state_immediately(env):
    for t in TICKS:
        env.feed.lanes[Lane.PRIMARY]._on_frame(json.dumps({"data": t}))
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE", "TCS", "HDFCBANK"]})
    update = await screen.until(lambda f: f.get("type") == "update" and len(f["quotes"]) == 3)
    assert {q["symbol"] for q in update["quotes"]} == {"RELIANCE", "TCS", "HDFCBANK"}


async def test_a_new_watch_list_replaces_the_old_one(env):
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE", "TCS"]})
    await screen.frame("watching")
    screen.send({"type": "watch", "symbols": ["HDFCBANK"], "id": "2"})
    await screen.frame("watching", id="2")
    assert env.feed.wanted() == ["NC1333"] and set(env.hub._interest) == {"NC1333"}
    env.tick(2885, 100.0, 10, NOW)                                      # dropped: no longer delivered
    assert await screen.quiet() == []


async def test_watch_can_cover_nse_and_bse_together(env):
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE"], "exchanges": ["NC", "bc"]})
    assert (await screen.frame("watching"))["count"] == 2
    assert env.feed.wanted() == ["BC500325", "NC2885"]
    env.tick(2885, 1.0, 10, NOW - timedelta(seconds=5))
    env.tick(500325, 2.0, 10, NOW - timedelta(seconds=5), exchange="BC")
    update = await screen.until(lambda f: f.get("type") == "update" and len(f["quotes"]) == 2)
    assert {(q["exchange"], q["ltp"]) for q in update["quotes"]} == {("NC", 1.0), ("BC", 2.0)}


@pytest.mark.parametrize("message,phrase", [({"symbols": "TCS"}, "must be a list"), ({}, "must be a list")])
async def test_bad_watch_requests(env, message, phrase):
    screen = await connect(env)
    screen.send({"type": "watch", **message})
    assert phrase in (await screen.frame("error"))["message"]


async def test_a_watch_beyond_the_limit_is_refused(env):
    env.hub.max_watch = 3
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["A", "B", "C", "D"]})
    assert "At most 3 symbols" in (await screen.frame("error"))["message"]


# ============================================================ bookkeeping

async def test_unsubscribe_releases_the_lease_and_stops_updates(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("snapshot")
    assert env.feed.wanted() == ["NC2885"]
    screen.send({"type": "unsubscribe", "id": "u", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("unsubscribed", id="u")
    assert env.feed.wanted() == [] and env.hub._interest == {}
    env.tick(2885, 100.0, 10, NOW)
    assert await screen.quiet() == []


async def test_unsubscribing_one_timeframe_keeps_the_others(env):
    screen = await connect(env)
    for label in ("1m", "5m"):
        screen.send({"type": "subscribe", "symbol": "RELIANCE", "timeframe": label})
    await screen.until(lambda f: f.get("type") == "snapshot" and f["timeframe"] == "5m")
    screen.send({"type": "unsubscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    await screen.frame("unsubscribed")
    assert env.feed.wanted() == ["NC2885"]
    env.clock.now = datetime(2026, 9, 9, 14, 6)
    env.tick(2885, 100.0, 10, datetime(2026, 9, 9, 14, 5, 40))
    env.tick(2885, 101.0, 20, datetime(2026, 9, 9, 14, 5, 50))
    update = await screen.until(lambda f: f.get("type") == "update" and f["candles"])
    assert {c["timeframe"] for c in update["candles"]} == {"5m"}


async def test_disconnecting_releases_everything(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE"})
    screen.send({"type": "watch", "symbols": ["TCS"]})
    await screen.frame("watching")
    assert len(env.feed.wanted()) == 2
    await screen.leave()
    assert env.feed.wanted() == [] and env.hub._interest == {} and env.hub.clients == {}


async def test_screens_are_independent_and_the_feed_holds_the_union(env):
    a, b = await connect(env), await connect(env)
    a.send({"type": "watch", "symbols": ["RELIANCE"]})
    b.send({"type": "watch", "symbols": ["RELIANCE", "TCS"]})
    await a.frame("watching")
    await b.frame("watching")
    assert env.feed.wanted() == ["NC11536", "NC2885"]
    await a.leave()
    assert env.feed.wanted() == ["NC11536", "NC2885"], "one screen leaving cannot revoke another's instruments"
    env.tick(2885, 100.0, 10, NOW - timedelta(seconds=5))
    assert (await b.until(lambda f: f.get("type") == "update" and f["quotes"]))["quotes"][0]["symbol"] == "RELIANCE"
    await b.leave()
    assert env.feed.wanted() == []


# ============================================================ robustness

async def test_garbage_messages_get_an_error_and_do_not_end_the_connection(env):
    screen = await connect(env)
    for junk in ("not json", "[1,2,3]", '"string"', "5", '{"type":"teleport"}', '{"no":"type"}'):
        screen.send(junk)
    await asyncio.sleep(0.1)
    assert len(screen.of("error")) == 6
    screen.send({"type": "ping", "id": "still-here"})
    await screen.frame("pong", id="still-here")


async def test_an_oversized_message_closes_the_connection(env):
    screen = await connect(env)
    screen.send("x" * (hub_module.MAX_MESSAGE_BYTES + 1))
    await asyncio.wait_for(screen.task, 2)
    assert screen.tr.closed[0] == 1009


async def test_an_unexpected_failure_in_a_request_is_contained(env, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("bug")
    monkeypatch.setattr(env.hub.service, "candles", boom)
    screen = await connect(env)
    screen.send({"type": "subscribe", "id": "x", "symbol": "RELIANCE"})
    assert "Internal error" in (await screen.frame("error", id="x"))["message"]
    screen.send({"type": "ping", "id": "ok"})
    await screen.frame("pong", id="ok")


async def test_a_stalled_client_is_dropped_without_holding_up_the_others(env, monkeypatch):
    monkeypatch.setattr(hub_module, "SEND_TIMEOUT_S", 0.05)
    slow, fast = await connect(env), await connect(env)
    for s in (slow, fast):
        s.send({"type": "watch", "symbols": ["RELIANCE"]})
        await s.frame("watching")
    slow.tr.block_sends = asyncio.Event()                                # its socket buffer is full
    for i in range(5):
        env.tick(2885, 100.0 + i, 10 + i, NOW - timedelta(seconds=5))
        await asyncio.sleep(0.03)
    assert (await fast.until(lambda f: f.get("type") == "update" and f["quotes"] and f["quotes"][0]["ltp"] == 104.0))
    await asyncio.wait_for(slow.task, 2)
    assert slow.tr.frames[-1].get("type") != "update" and len(env.hub.clients) == 1


async def test_stop_closes_every_client(env):
    screen = await connect(env)
    await env.hub.stop()
    assert screen.tr.closed[0] == 1001


async def test_the_session_token_is_never_echoed_back(env):
    screen = await connect(env)
    screen.send({"type": "subscribe", "symbol": "RELIANCE"})
    screen.send({"type": "watch", "symbols": ["TCS"]})
    await screen.frame("watching")
    env.tick(2885, 100.0, 10, NOW)
    await asyncio.sleep(0.05)
    assert env.token not in json.dumps(screen.tr.frames)


# ================================================================== status

def bare_client() -> Client:
    return Client("x", FakeTransport())


async def test_diagnose_tells_the_silences_apart(env):
    client = bare_client()
    assert env.hub.diagnose(client)[0] == "idle"
    client.unresolved = ["NOPE:NC"]
    assert env.hub.diagnose(client)[0] == "no_instruments"
    client.watch = {"NC2885": ("RELIANCE", "NC")}
    client.unresolved = []
    assert env.hub.diagnose(client)[0] == "no_broker_session"

    env.feed.primary.restore(api_key="K", secret_key=None, access_token="T", issued_at=None)
    state, detail = env.hub.diagnose(client)
    assert state == "feed_down" and detail == "Feed not connected."

    env.feed.lanes[Lane.PRIMARY]._ws = object()                         # pretend the socket is open
    assert env.hub.diagnose(client)[0] == "no_ticks"                    # open, market open, nothing received

    env.feed.lanes[Lane.PRIMARY].ticks_received = 40
    assert env.hub.diagnose(client)[0] == "ticks_unmatched"             # ticks arrive but none can be keyed

    env.feed.lanes[Lane.PRIMARY].ticks["NC9999"] = {"ltp": 1}
    assert env.hub.diagnose(client)[0] == "waiting"                     # others tick, ours has not yet

    env.feed.lanes[Lane.PRIMARY].ticks["NC2885"] = {"ltp": 1}
    assert env.hub.diagnose(client) == ("live", "Live market data.")

    env.clock.now = datetime(2026, 9, 9, 18, 0)
    assert env.hub.diagnose(client)[0] == "market_closed"


async def test_status_frames_are_sent_on_change_only(env):
    env.hub.start()
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE"]})
    await screen.frame("status", state="no_broker_session")
    seen = len(screen.of("status"))
    await asyncio.sleep(0.12)                                            # several status intervals pass
    assert len(screen.of("status")) == seen, "an unchanged state must not be re-sent"
    env.feed.primary.restore(api_key="K", secret_key=None, access_token="T", issued_at=None)
    await screen.frame("status", state="feed_down")
    states = [f["state"] for f in screen.of("status")]
    # ("idle" may legitimately precede: the loop can tick between sign-in and the watch request.)
    assert states[-2:] == ["no_broker_session", "feed_down"]
    assert all(a != b for a, b in zip(states, states[1:])), f"a state was repeated back-to-back: {states}"
    assert screen.of("status")[-1]["market"]["state"] == "OPEN"


# ===================================================== cancellation safety

async def test_subscriptions_are_released_even_when_the_connection_task_is_cancelled(env):
    """Under a cancel scope (how the test client and some servers stop a connection),
    cancellation is LEVEL-triggered: every later await raises at once. Bookkeeping
    placed after an await in the cleanup would never run, leaking the feed leases."""
    import anyio

    transport = FakeTransport()

    async def run():
        with anyio.CancelScope() as scope:
            run.scope = scope
            await env.hub.serve(transport)

    task = asyncio.create_task(run())
    transport.push({"type": "auth", "token": env.token})
    transport.push({"type": "subscribe", "symbol": "RELIANCE", "timeframe": "1m"})
    transport.push({"type": "watch", "symbols": ["TCS"]})
    for _ in range(200):
        if sorted(env.feed.wanted()) == ["NC11536", "NC2885"]:
            break
        await asyncio.sleep(0.01)
    assert sorted(env.feed.wanted()) == ["NC11536", "NC2885"]

    run.scope.cancel()
    await asyncio.wait_for(task, 2)
    assert env.feed.wanted() == [], "the feed must not keep subscribing for a client that is gone"
    assert env.hub._interest == {} and env.hub.clients == {}


async def test_a_plain_task_cancel_also_releases_everything(env):
    screen = await connect(env)
    screen.send({"type": "watch", "symbols": ["RELIANCE", "TCS"]})
    await screen.frame("watching")
    screen.task.cancel()
    await asyncio.gather(screen.task, return_exceptions=True)
    assert env.feed.wanted() == [] and env.hub._interest == {} and env.hub.clients == {}
