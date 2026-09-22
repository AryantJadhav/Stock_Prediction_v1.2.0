"""The live feed against a local WebSocket server that behaves like Sharekhan's stream.

The fake speaks the documented protocol, can drop connections, and can refuse
the upgrade with HTTP 200 -- which is how the real server answers a bad token
(observed against stream.sharekhan.com).
"""
import asyncio
import json
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.asyncio.server import serve

from app.broker.feed import CHUNK, FeedConnection, LiveFeed
from app.broker.router import Lane
from app.broker.session import BrokerSession

TICKS = json.loads((Path(__file__).parent / "fixtures" / "live_ticks.json").read_text())
FAST = dict(backoff=(0.05, 0.05), ping_interval=5, ping_timeout=5, open_timeout=2)


@dataclass
class Conn:
    token: str
    ws: object
    messages: list = field(default_factory=list)
    closed: bool = False


class FakeStream:
    def __init__(self):
        self.connections: list[Conn] = []
        self.attempts = 0
        self.reject = False

    async def start(self):
        self.server = await serve(self._handler, "127.0.0.1", 0, process_request=self._process)
        self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    def _process(self, connection, request):
        self.attempts += 1
        if self.reject:
            return connection.respond(HTTPStatus.OK, "not a websocket\n")

    async def _handler(self, ws):
        token = parse_qs(urlparse(ws.request.path).query)["ACCESS_TOKEN"][0]
        conn = Conn(token, ws)
        self.connections.append(conn)
        try:
            async for raw in ws:
                conn.messages.append(json.loads(raw))
        finally:
            conn.closed = True

    async def send(self, payload, conn: int = -1):
        await self.connections[conn].ws.send(payload if isinstance(payload, str) else json.dumps(payload))

    async def drop(self, conn: int = -1):
        await self.connections[conn].ws.close()

    async def stop(self):
        self.server.close()
        await self.server.wait_closed()


@pytest.fixture
async def stream():
    fake = await FakeStream().start()
    yield fake
    await fake.stop()


def live(token: str = "TOK-1") -> BrokerSession:
    session = BrokerSession("primary")
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token=token, issued_at=None)   # issued now
    return session


async def until(predicate, timeout: float = 3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


@pytest.fixture
async def conn(stream):
    made: list[FeedConnection] = []

    def build(session=None, **kw) -> FeedConnection:
        feed = FeedConnection("primary", session or live(), url=stream.url, **{**FAST, **kw})
        made.append(feed)
        return feed

    yield build
    for feed in made:
        await feed.stop()


def feed_requests(c: Conn):
    return [m for m in c.messages if m.get("action") == "feed"]


# --------------------------------------------------------------- wire format

async def test_opens_with_the_subscribe_handshake_then_one_feed_request(stream, conn):
    feed = conn()
    feed.set_wanted({"NC2885", "NC1594"})
    feed.start()
    await until(lambda: stream.connections and len(stream.connections[0].messages) >= 2)
    first = stream.connections[0]
    assert first.token == "TOK-1"
    assert first.messages[0] == {"action": "subscribe", "key": ["feed"], "value": [""]}
    assert first.messages[1] == {"action": "feed", "key": ["ltp"], "value": ["NC1594,NC2885"]}
    assert feed.connected and feed.status()["subscribed"] == 2


async def test_large_subscriptions_are_chunked(stream, conn):
    feed = conn()
    feed.set_wanted({f"NC{i}" for i in range(450)})
    feed.start()
    await until(lambda: stream.connections and len(feed_requests(stream.connections[0])) == 3)
    sizes = [len(m["value"][0].split(",")) for m in feed_requests(stream.connections[0])]
    assert sizes == [CHUNK, CHUNK, 50] and feed.status()["subscribed"] == 450


async def test_only_the_delta_is_sent_when_the_set_changes(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1", "NC2"})
    feed.start()
    await until(lambda: feed.status()["subscribed"] == 2)
    feed.set_wanted({"NC1", "NC2", "NC3"})
    await until(lambda: feed.status()["subscribed"] == 3)
    requests = feed_requests(stream.connections[0])
    assert [m["value"][0] for m in requests] == ["NC1,NC2", "NC3"]
    feed.set_wanted({"NC1", "NC2", "NC3"})                                  # unchanged: nothing resent
    await asyncio.sleep(0.15)
    assert len(feed_requests(stream.connections[0])) == 2


async def test_removed_instruments_are_unsubscribed_and_their_ticks_forgotten(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1594", "NC2885"})
    feed.start()
    await until(lambda: feed.status()["subscribed"] == 2)
    await stream.send({"data": TICKS, "message": "feed", "status": 100})
    await until(lambda: "NC1594" in feed.ticks and "NC2885" in feed.ticks)
    feed.set_wanted({"NC2885"})
    await until(lambda: any(m["action"] == "unsubscribe" for m in stream.connections[0].messages))
    drop = next(m for m in stream.connections[0].messages if m["action"] == "unsubscribe")
    assert drop == {"action": "unsubscribe", "key": ["feed"], "value": ["NC1594"]}
    assert "NC1594" not in feed.ticks and "NC2885" in feed.ticks


# ------------------------------------------------------------------- ticks

async def test_ticks_are_keyed_and_previous_close_is_derived(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1594"})
    feed.start()
    await until(lambda: stream.connections)
    real = next(t for t in TICKS if t["scripCode"] == 1594)
    await stream.send({"data": real, "message": "feed", "status": 100})
    await until(lambda: "NC1594" in feed.ticks)
    row = feed.ticks["NC1594"]
    assert row["ltp"] == real["ltp"] and row["previousClose"] == real["close"]
    assert feed.status()["ticksReceived"] == 1 and feed.status()["streaming"] == 1


async def test_a_snapshot_frame_carries_every_instrument_at_once(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: stream.connections)
    await stream.send({"data": TICKS, "message": "feed", "status": 100})
    await until(lambda: len(feed.ticks) == 5)
    assert feed.ticks_received == len(TICKS)


async def test_handshake_acks_pongs_and_junk_are_not_ticks(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: stream.connections)
    for frame in ({"data": "connected", "message": "connect", "status": 100},
                  {"data": "subscribed", "message": "subscribe", "status": 100}, "pong", "PONG", "{not json"):
        await stream.send(frame)
    await stream.send({"data": TICKS[0], "message": "feed"})                # then a real one, as a barrier
    await until(lambda: feed.ticks_received == 1)
    assert feed.bad_frames == 1 and len(feed.ticks) == 1
    assert feed.samples == [TICKS[0]]


async def test_only_a_few_raw_samples_are_kept(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: stream.connections)
    await stream.send({"data": TICKS * 3, "message": "feed"})
    await until(lambda: feed.ticks_received == len(TICKS) * 3)
    assert len(feed.samples) == 8


# ---------------------------------------------------------------- resilience

async def test_a_dropped_connection_reconnects_and_resubscribes_everything(stream, conn):
    feed = conn()
    feed.set_wanted({"NC1", "NC2", "NC3"})
    feed.start()
    await until(lambda: feed.status()["subscribed"] == 3)
    await stream.drop()
    await until(lambda: len(stream.connections) == 2 and feed.status()["subscribed"] == 3)
    again = stream.connections[1]
    assert again.messages[0]["action"] == "subscribe"
    assert feed_requests(again)[0]["value"] == ["NC1,NC2,NC3"], "the SDK's resubscribe hook is an empty stub"
    assert feed.status()["error"] is None                                   # recovered: no stale error


async def test_repeated_drops_back_off_instead_of_spinning(stream, conn):
    feed = conn(backoff=(0.3,))
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: stream.connections)
    for _ in range(3):
        n = len(stream.connections)
        await stream.drop()
        await until(lambda: len(stream.connections) > n, 3)
    assert len(stream.connections) == 4                                      # 1 + three deliberate drops
    assert "closed by Sharekhan" in (feed.last_error or "") or feed.connected


async def test_a_changed_access_token_reconnects_with_the_new_one(stream, conn):
    session = live("TOK-OLD")
    feed = conn(session)
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: stream.connections)
    assert stream.connections[0].token == "TOK-OLD"
    session.restore(api_key=None, secret_key=None, access_token="TOK-NEW", issued_at=None)
    feed.token_changed()
    await until(lambda: len(stream.connections) == 2)
    assert stream.connections[1].token == "TOK-NEW"
    await until(lambda: stream.connections[0].closed and feed.status()["subscribed"] == 1)


async def test_a_refused_token_is_explained_and_not_retried_in_a_tight_loop(stream, conn):
    stream.reject = True
    feed = conn(rejected_backoff=30)
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: feed.last_error is not None)
    assert "refused" in feed.last_error and "expired" in feed.last_error and "HTTP 200" in feed.last_error
    await asyncio.sleep(0.4)
    assert stream.attempts == 1, "must not hammer the server after a refusal"
    assert not feed.connected


async def test_a_new_token_cuts_the_refusal_backoff_short(stream, conn):
    stream.reject = True
    session = live("TOK-BAD")
    feed = conn(session, rejected_backoff=30)
    feed.set_wanted({"NC1"})
    feed.start()
    await until(lambda: feed.last_error is not None)
    stream.reject = False
    session.restore(api_key=None, secret_key=None, access_token="TOK-GOOD", issued_at=None)
    feed.token_changed()
    await until(lambda: stream.connections and feed.connected)
    assert stream.connections[0].token == "TOK-GOOD" and feed.last_error is None


async def test_an_unreachable_server_backs_off_and_recovers(stream, conn):
    feed = FeedConnection("primary", live(), url="ws://127.0.0.1:1", **FAST)   # nothing listens there
    try:
        feed.set_wanted({"NC1"})
        feed.start()
        await until(lambda: feed.last_error is not None)
        assert "disconnected" in feed.last_error and not feed.connected
    finally:
        await feed.stop()


async def test_nothing_connects_until_there_is_both_a_usable_token_and_something_to_watch(stream, conn):
    session = BrokerSession("primary")                                       # no token at all
    feed = conn(session)
    feed.start()
    feed.set_wanted({"NC1"})
    await asyncio.sleep(0.2)
    assert stream.attempts == 0                                              # wanted, but no session
    session.restore(api_key="K", secret_key=None, access_token="TOK", issued_at=None)
    feed.token_changed()
    await until(lambda: feed.connected)
    feed.set_wanted(set())                                                   # nothing wanted: release the socket
    await until(lambda: not feed.connected and stream.connections[0].closed)
    await asyncio.sleep(0.2)
    assert stream.attempts == 1                                              # and no reconnect storm


async def test_an_expired_token_is_never_sent(stream, conn):
    from datetime import datetime, timedelta, timezone
    session = BrokerSession("primary")
    session.restore(api_key="K", secret_key=None, access_token="OLD",
                    issued_at=datetime.now(timezone.utc) - timedelta(days=2))
    feed = conn(session)
    feed.set_wanted({"NC1"})
    feed.start()
    await asyncio.sleep(0.25)
    assert stream.attempts == 0 and not feed.connected


async def test_the_access_token_never_appears_in_status_or_errors():
    """The token rides in the URL, so error text must be scrubbed."""
    secret = "SUPER-SECRET-TOKEN-VALUE"
    feed = FeedConnection("primary", live(secret), url="ws://127.0.0.1:1", **FAST)
    try:
        feed.set_wanted({"NC1"})
        feed.start()
        await until(lambda: feed.last_error is not None)
        assert secret not in json.dumps(feed.status())
        assert FeedConnection._scrub(f"failed for wss://x?ACCESS_TOKEN={secret}", secret).count(secret) == 0
    finally:
        await feed.stop()


# --------------------------------------------------- leases and lane routing

@pytest.fixture
async def feed_pair(stream):
    made = []

    def build(primary="P-TOK", secondary=None) -> LiveFeed:
        second = BrokerSession("secondary")
        if secondary:
            second.restore(api_key="K2", secret_key=None, access_token=secondary, issued_at=None)
        feed = LiveFeed(live(primary), second, url=stream.url, **FAST)
        feed.start()
        made.append(feed)
        return feed

    yield build
    for feed in made:
        await feed.stop()


async def test_leases_are_independent_and_the_union_is_subscribed(stream, feed_pair):
    feed = feed_pair()
    feed.watch("browser", ["NC1", "NC2"])
    feed.watch("quotes", ["NC2", "NC3"])
    await until(lambda: feed.status()["subscribed"] == 3)
    assert feed.wanted() == ["NC1", "NC2", "NC3"] and feed.status()["leases"] == {"browser": 2, "quotes": 2}

    await stream.send({"data": [{"exchangeCode": "NC", "scripCode": n, "ltp": n * 10, "close": 1} for n in (1, 2, 3)]})
    await until(lambda: feed.status()["streaming"] == 3)

    feed.watch("browser", [])                                # one owner leaves...
    await until(lambda: feed.status()["subscribed"] == 2)
    assert feed.wanted() == ["NC2", "NC3"]                   # ...and cannot revoke the other's instruments
    assert feed.snapshot(["NC1", "NC2", "NC3"]).keys() == {"NC2", "NC3"}


async def test_one_owner_replacing_its_list_does_not_disturb_another(stream, feed_pair):
    """The bug leasing exists to prevent: callers wiping each other's subscriptions every second."""
    feed = feed_pair()
    feed.watch("bars", ["NC9"])
    await until(lambda: feed.status()["subscribed"] == 1)
    await stream.send({"data": {"exchangeCode": "NC", "scripCode": 9, "ltp": 5, "close": 4}})
    await until(lambda: "NC9" in feed.snapshot(["NC9"]))
    for _ in range(5):                                                       # the price screen polls every second
        feed.watch("quotes", ["NC1", "NC2"])
        feed.watch("quotes", ["NC1", "NC2"])
        await asyncio.sleep(0.02)
    assert feed.snapshot(["NC9"]).keys() == {"NC9"}, "another owner's cached tick was wiped"


async def test_bse_goes_to_the_second_session_when_it_is_connected(stream, feed_pair):
    feed = feed_pair(secondary="S-TOK")
    feed.watch("quotes", ["NC1", "NC2", "BC500325"])
    await until(lambda: {c.token for c in stream.connections} == {"P-TOK", "S-TOK"}
                and feed.status()["subscribed"] == 3)
    by_token = {c.token: feed_requests(c)[0]["value"][0] for c in stream.connections}
    assert by_token == {"P-TOK": "NC1,NC2", "S-TOK": "BC500325"}
    assert feed.status()["routing"]["secondary"] == 1


async def test_bse_moves_to_the_first_session_when_the_second_is_missing(stream, feed_pair):
    feed = feed_pair()
    feed.watch("quotes", ["NC1", "BC500325"])
    await until(lambda: feed.status()["subscribed"] == 2)
    assert {c.token for c in stream.connections} == {"P-TOK"}
    assert "BSE instruments moved" in feed.status()["routing"]["note"]


async def test_ticks_from_either_session_are_found_in_one_snapshot(stream, feed_pair):
    feed = feed_pair(secondary="S-TOK")
    feed.watch("quotes", ["NC2885", "BC500325"])
    await until(lambda: len(stream.connections) == 2)
    by_token = {c.token: i for i, c in enumerate(stream.connections)}
    await stream.send({"data": {"exchangeCode": "NC", "scripCode": 2885, "ltp": 1.0, "close": 1}}, by_token["P-TOK"])
    await stream.send({"data": {"exchangeCode": "BC", "scripCode": 500325, "ltp": 2.0, "close": 1}}, by_token["S-TOK"])
    await until(lambda: len(feed.snapshot(["NC2885", "BC500325"])) == 2)
    snap = feed.snapshot(["nc2885", "BC500325", "NC0"])
    assert snap["NC2885"]["ltp"] == 1.0 and snap["BC500325"]["ltp"] == 2.0 and "NC0" not in snap


async def test_session_changed_reroutes_and_reconnects(stream, feed_pair):
    feed = feed_pair()
    feed.watch("quotes", ["NC1", "BC2"])
    await until(lambda: feed.status()["subscribed"] == 2)
    feed.secondary.restore(api_key="K2", secret_key=None, access_token="S-TOK", issued_at=None)
    feed.session_changed()                                                    # a second login just happened
    await until(lambda: feed.lanes[Lane.SECONDARY].connected and feed.lanes[Lane.SECONDARY].status()["subscribed"] == 1)
    assert feed.lanes[Lane.PRIMARY].wanted == {"NC1"}


async def test_stop_releases_everything(stream, feed_pair):
    feed = feed_pair()
    feed.watch("quotes", ["NC1"])
    await until(lambda: feed.status()["connected"])
    await feed.stop()
    assert not feed.status()["connected"] and feed.wanted() == []
    await until(lambda: stream.connections[0].closed)
