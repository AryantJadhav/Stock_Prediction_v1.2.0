"""/api/candles, /api/market/status and the real /ws/market socket through the FastAPI app."""
import json
import time
from datetime import datetime, timedelta

import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.market import origin_allowed
from app.broker.router import Lane
from app.market.history import HistoryReader
from app.market.service import CandleService
from tests.conftest import sign_in
from tests.test_clock_history_service import FakeDb, minute_rows
from tests.test_sharekhan_api import sharekhan_mock

NOW = datetime(2026, 9, 9, 14, 5, 30)     # a Wednesday, inside the session


def stamp(moment):
    return moment.strftime("%d/%m/%Y %H:%M:%S")


@pytest.fixture
def app(make_client, keys):
    client = make_client(sharekhan=sharekhan_mock())
    state = client.app.state
    state.builder._now = lambda: NOW            # fixed clock so the tests do not depend on the time of day
    state.clock._now = lambda: NOW
    yesterday = datetime(2026, 9, 8, 15, 0)
    state.candle_service = CandleService(state.builder, HistoryReader(FakeDb(minute_rows(yesterday, 30, base=2800.0))))
    state.hub.service = state.candle_service
    client.headers_a = sign_in(client, keys, sub="user_a")
    client.token = client.headers_a["Authorization"].split()[1]
    return client


def inject(client, scrip, price, qty, when, exchange="NC"):
    """Deliver a raw tick frame on the app's own event loop, as the socket reader would."""
    frame = json.dumps({"data": {"exchangeCode": exchange, "scripCode": scrip, "ltp": price, "close": 100.0,
                                 "qty": qty, "ltt": stamp(when)}, "message": "feed", "status": 100})
    lane = client.app.state.feed.lanes[Lane.PRIMARY]
    client.portal.call(lane._on_frame, frame)


def wait_until(predicate, timeout=3.0):
    end = time.time() + timeout
    while not predicate():
        assert time.time() < end, "condition not met in time"
        time.sleep(0.01)


# ============================================================ origin check

@pytest.mark.parametrize("origin,host,ok", [
    (None, "localhost:8081", True),                              # non-browser client
    ("http://localhost:8081", "localhost:8081", True),
    ("http://LOCALHOST:8081", "localhost:8081", True),
    ("http://evil.example", "localhost:8081", False),
    ("http://localhost:9999", "localhost:8081", False),
    ("http://localhost:8081.evil.example", "localhost:8081", False),
    ("null", "localhost:8081", False),
    ("http://localhost:8081", None, False),
])
def test_only_the_apps_own_origin_may_open_the_socket(origin, host, ok):
    assert origin_allowed(origin, host) is ok


# =========================================================== REST candles

def test_candles_need_a_session(app):
    assert app.get("/api/candles/RELIANCE").status_code == 401
    assert app.get("/api/market/status").status_code == 401


@pytest.mark.parametrize("url,phrase", [
    ("/api/candles/RELIANCE?timeframe=2m", "Unknown timeframe"),
    ("/api/candles/RELIANCE?exchange=MX", "Candles are available for NC and BC"),
    ("/api/candles/RELIANCE?exchange=N", "valid symbol and two-letter"),
    ("/api/candles/bad%20symbol!", "valid symbol"),
])
def test_candle_requests_are_validated(app, url, phrase):
    response = app.get(url, headers=app.headers_a)
    assert response.status_code == 400 and phrase in response.json()["message"]


@pytest.mark.parametrize("limit", [0, -1, 1501, "x"])
def test_the_limit_is_bounded(app, limit):
    assert app.get(f"/api/candles/RELIANCE?limit={limit}", headers=app.headers_a).status_code == 422


def test_stored_history_and_live_candles_are_merged_oldest_first(app):
    inject(app, 2885, 2900.0, 1000, NOW - timedelta(seconds=10))
    inject(app, 2885, 2905.0, 1300, NOW - timedelta(seconds=5))
    body = app.get("/api/candles/reliance?timeframe=5m&limit=50", headers=app.headers_a).json()
    assert (body["symbol"], body["exchange"], body["timeframe"]) == ("RELIANCE", "NC", "5m")
    times = [c["iso"] for c in body["candles"]]
    assert times == sorted(times) and times[0].startswith("2026-09-08T15:00") and times[-1] == "2026-09-09T14:05"
    live = body["candles"][-1]
    assert (live["open"], live["close"], live["volume"]) == (2900.0, 2905.0, 300)
    assert body["sources"]["database"] >= 1 and body["sources"]["live"] == 1 and body["note"] is None
    assert "wall-clock" in body["chartTime"]


def test_an_unknown_symbol_still_returns_whatever_is_stored(app):
    body = app.get("/api/candles/NOTINMASTER?timeframe=1m", headers=app.headers_a).json()
    assert body["sources"]["live"] == 0 and len(body["candles"]) > 0        # the fake database serves any table


def test_no_data_anywhere_is_an_explained_empty_list(app):
    app.app.state.candle_service = CandleService(app.app.state.builder, HistoryReader(FakeDb([])))
    body = app.get("/api/candles/RELIANCE", headers=app.headers_a).json()
    assert body["candles"] == [] and "No stored history" in body["note"]


def test_market_status(app):
    body = app.get("/api/market/status", headers=app.headers_a).json()
    assert body["clock"]["state"] == "OPEN" and body["clock"]["tradingDay"] is True
    assert body["hub"]["clients"] == 0 and set(body["feed"]["lanes"]) == {"primary", "secondary"}


# ================================================================= socket

def open_socket(app, **kw):
    return app.websocket_connect("/ws/market", **kw)


def authenticate(ws, token):
    ws.send_json({"type": "auth", "token": token})
    return ws.receive_json()


def test_the_socket_authenticates_subscribes_and_streams_end_to_end(app):
    with open_socket(app) as ws:
        ready = authenticate(ws, app.token)
        assert ready["type"] == "ready" and ready["user"] == "Asha Rao" and ready["market"]["state"] == "OPEN"

        ws.send_json({"type": "subscribe", "id": 1, "symbol": "RELIANCE", "exchange": "NC", "timeframe": "1m", "limit": 50})
        snap = ws.receive_json()
        assert snap["type"] == "snapshot" and snap["id"] == 1 and snap["sources"]["database"] > 0
        assert app.app.state.feed.wanted() == ["NC2885"]

        inject(app, 2885, 2900.0, 1000, NOW - timedelta(seconds=10))
        inject(app, 2885, 2910.0, 1250, NOW - timedelta(seconds=4))
        seen = None
        for _ in range(20):
            frame = ws.receive_json()
            if frame["type"] == "update" and frame["quotes"] and frame["quotes"][0]["ltp"] == 2910.0:
                seen = frame
                break
        assert seen is not None
        (candle,) = seen["candles"]
        assert (candle["iso"], candle["open"], candle["close"], candle["volume"]) == ("2026-09-09T14:05", 2900.0, 2910.0, 250)
        assert seen["quotes"][0]["previousClose"] == 100.0

    wait_until(lambda: app.app.state.hub.clients == {} and app.app.state.feed.wanted() == [])   # cleaned up on disconnect


def test_a_wrong_token_is_told_and_disconnected(app):
    with open_socket(app) as ws:
        reply = authenticate(ws, "not-a-real-token")
        assert reply["type"] == "error" and reply["code"] == "unauthorised"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4401


def test_a_message_before_auth_is_refused(app):
    with open_socket(app) as ws:
        ws.send_json({"type": "subscribe", "symbol": "RELIANCE"})
        assert ws.receive_json()["code"] == "unauthorised"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert app.app.state.feed.wanted() == []


def test_a_cross_origin_page_cannot_even_open_the_socket(app):
    with pytest.raises(WebSocketDisconnect):
        with open_socket(app, headers={"origin": "http://evil.example"}) as ws:
            ws.send_json({"type": "auth", "token": app.token})
            ws.receive_json()


def test_the_apps_own_origin_is_allowed(app):
    with open_socket(app, headers={"origin": "http://testserver"}) as ws:
        assert authenticate(ws, app.token)["type"] == "ready"


def test_watch_over_the_real_socket(app):
    with open_socket(app) as ws:
        authenticate(ws, app.token)
        ws.send_json({"type": "watch", "id": "w", "symbols": ["RELIANCE", "TCS", "NOPE"]})
        reply = ws.receive_json()
        assert reply == {"type": "watching", "id": "w", "count": 2, "unresolved": ["NOPE:NC"]}
        inject(app, 11536, 3800.0, 10, NOW - timedelta(seconds=3))
        for _ in range(10):
            frame = ws.receive_json()
            if frame["type"] == "update" and frame["quotes"]:
                assert frame["quotes"][0]["symbol"] == "TCS"
                break
        else:
            pytest.fail("no update received")


def test_two_browser_tabs_are_independent(app):
    with open_socket(app) as one, open_socket(app) as two:
        authenticate(one, app.token)
        authenticate(two, app.token)
        one.send_json({"type": "watch", "symbols": ["RELIANCE"]})
        two.send_json({"type": "watch", "symbols": ["TCS"]})
        one.receive_json()
        two.receive_json()
        assert app.app.state.feed.wanted() == ["NC11536", "NC2885"]
    wait_until(lambda: app.app.state.feed.wanted() == [])
