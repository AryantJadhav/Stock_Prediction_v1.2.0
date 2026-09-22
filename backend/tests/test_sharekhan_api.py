"""Sharekhan session endpoints, live prices and the broker tick path, end to end
through the HTTP API with a mocked Sharekhan and an in-memory Supabase."""
import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.broker.handshake import NONCE
from app.broker.router import Lane
from tests.conftest import FakeSupabase, sign_in

FIX = Path(__file__).parent / "fixtures"
NC = json.loads((FIX / "master_nc_sample.json").read_text())
BC = json.loads((FIX / "master_bc_sample.json").read_text())
TICKS = json.loads((FIX / "live_ticks.json").read_text())
SECRET = "0123456789abcdef0123456789abcdef"
USER = "user_a"


def sharekhan_mock(token_response=None, calls=None):
    """A stand-in for api.sharekhan.com: public master, and an access-token endpoint."""
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        path = request.url.path
        if path == "/skapi/services/master/NC":
            return httpx.Response(200, json=NC)
        if path == "/skapi/services/master/BC":
            return httpx.Response(200, json=BC)
        if path == "/skapi/services/access/token":
            return httpx.Response(200, json=token_response or {"status": 200, "data": {"token": "ACCESS-1", "customerId": 4321}})
        raise AssertionError(f"unexpected Sharekhan request: {request.method} {request.url}")
    return handler


def redirect_url(plain="REQ1|4321"):
    sealed = AESGCM(SECRET.encode()).encrypt(NONCE, plain.encode(), None)
    return "http://127.0.0.1/?RequestToken=" + base64.urlsafe_b64encode(sealed).decode() + "&state=12345"


@pytest.fixture
def app(make_client, keys):
    calls = []
    client = make_client(sharekhan=sharekhan_mock(calls=calls))
    client.calls = calls
    client.headers_a = sign_in(client, keys, sub=USER)
    return client


def arm(client, headers=None):
    return client.post("/api/sharekhan/configure", headers=headers or client.headers_a,
                       json={"apiKey": "KEY", "secretKey": SECRET})


# ---------------------------------------------------------------- authentication

ENDPOINTS = [
    ("post", "/api/sharekhan/configure", {"apiKey": "k"}), ("get", "/api/sharekhan/login-url", None),
    ("post", "/api/sharekhan/connect", {"requestToken": "t"}), ("post", "/api/sharekhan/restore", None),
    ("get", "/api/sharekhan/session", None), ("post", "/api/sharekhan/customer-id", {"customerId": "1"}),
    ("get", "/api/sharekhan/instruments", None), ("get", "/api/sharekhan/scrip-codes?symbols=TCS", None),
    ("post", "/api/sharekhan/scrip-codes", {"symbols": ["TCS"]}),
    ("post", "/api/sharekhan/secondary/configure", {"apiKey": "k"}), ("get", "/api/sharekhan/secondary/login-url", None),
    ("post", "/api/sharekhan/secondary/connect", {"requestToken": "t"}),
    ("post", "/api/sharekhan/secondary/restore", None), ("get", "/api/sharekhan/secondary/status", None),
    ("post", "/api/live/watch", {"symbols": ["TCS"]}), ("get", "/api/live/status", None),
]


@pytest.mark.parametrize("method,url,body", ENDPOINTS, ids=lambda v: v if isinstance(v, str) else "")
def test_every_endpoint_requires_a_session(app, method, url, body):
    """The old backend left most of these open to anyone who could reach the port."""
    kwargs = {"json": body} if body is not None else {}
    response = getattr(app, method)(url, **kwargs)
    assert response.status_code == 401 and response.json()["message"] == "Not signed in"
    assert not app.calls, "an unauthenticated request must not cause any Sharekhan traffic"


# ------------------------------------------------------------------ login flow

def test_configure_then_login_url(app):
    assert app.get("/api/sharekhan/login-url", headers=app.headers_a).json()["code"] == "broker_not_configured"
    assert arm(app).json() == {"configured": True}
    url = app.get("/api/sharekhan/login-url", headers=app.headers_a).json()["url"]
    assert url.startswith("https://api.sharekhan.com/skapi/auth/login.html?api_key=KEY")


def test_configure_requires_a_key(app):
    assert app.post("/api/sharekhan/configure", headers=app.headers_a, json={"apiKey": "  "}).status_code == 400


def test_session_status_before_and_after_connect(app):
    before = app.get("/api/sharekhan/session", headers=app.headers_a).json()
    assert before["present"] is False and before["configured"] is False and "secretKey" not in json.dumps(before)
    arm(app)
    response = app.post("/api/sharekhan/connect", headers=app.headers_a, json={"requestToken": redirect_url()})
    assert response.json() == {"connected": True, "tokenSaved": True}
    after = app.get("/api/sharekhan/session", headers=app.headers_a).json()
    assert after["present"] and not after["expiredLikely"] and after["customerId"] == "4321"
    assert after["configured"] and after["hasSecret"] and "ACCESS-1" not in json.dumps(after)


def test_connect_sends_the_vendor_shaped_request_and_stores_the_token_encrypted(app):
    fake: FakeSupabase = app.app.state.supabase
    arm(app)
    app.post("/api/sharekhan/connect", headers=app.headers_a, json={"requestToken": redirect_url("A1|B2")})
    sent = json.loads(next(r for r in app.calls if r.url.path.endswith("/access/token")).content)
    assert sent["apiKey"] == "KEY" and sent["state"] == 12345
    # what we POST is the re-encrypted swapped pair
    opened = AESGCM(SECRET.encode()).decrypt(NONCE, base64.b64decode(sent["requestToken"]), None)
    assert opened == b"B2|A1"
    row = fake.tables["user_broker_credentials"][USER]
    assert row["access_token"] != "ACCESS-1" and row["token_issued_at"]


def test_a_supabase_outage_does_not_turn_a_good_login_into_a_failure(make_client, keys):
    class Broken(FakeSupabase):
        async def upsert(self, *a):
            raise RuntimeError("down")
    client = make_client(supabase=Broken(), sharekhan=sharekhan_mock())
    headers = sign_in(client, keys)
    arm(client, headers)
    response = client.post("/api/sharekhan/connect", headers=headers, json={"requestToken": redirect_url()})
    assert response.json() == {"connected": True, "tokenSaved": False}
    assert client.get("/api/sharekhan/session", headers=headers).json()["present"] is True


def test_connect_failures_are_actionable(app):
    arm(app)
    for body, status, phrase in [({"requestToken": ""}, 400, "No request token"),
                                 ({"requestToken": "garbage"}, 400, "decrypt")]:
        response = app.post("/api/sharekhan/connect", headers=app.headers_a, json=body)
        assert response.status_code == status and phrase in response.json()["message"]
    assert app.get("/api/sharekhan/session", headers=app.headers_a).json()["present"] is False


def test_connect_before_configure_says_what_to_do(app):
    response = app.post("/api/sharekhan/connect", headers=app.headers_a, json={"requestToken": "x"})
    assert response.status_code == 428 and response.json()["code"] == "broker_not_configured"


def test_a_token_less_response_is_a_502_naming_the_fields(make_client, keys):
    client = make_client(sharekhan=sharekhan_mock({"status": 401, "message": "Invalid request token"}))
    headers = sign_in(client, keys)
    arm(client, headers)
    response = client.post("/api/sharekhan/connect", headers=headers, json={"requestToken": redirect_url()})
    assert response.status_code == 502 and "Invalid request token" in response.json()["message"]


def test_customer_id_can_be_set_by_hand(app):
    assert app.post("/api/sharekhan/customer-id", headers=app.headers_a, json={"customerId": " 99 "}).json() == {"customerId": "99"}
    assert app.post("/api/sharekhan/customer-id", headers=app.headers_a, json={"customerId": " "}).status_code == 400


# ---------------------------------------------------------------------- restore

def seed(app, *, token="SAVED-TOKEN", issued=None, customer="777"):
    """Put credentials in the fake Supabase the way /api/broker/* would."""
    store = app.app.state.credentials
    import asyncio
    async def go():
        await store.save(USER, "SAVED-KEY", SECRET, customer)
        if token:
            await store.save_access_token(USER, token)
            if issued:
                await app.app.state.supabase.upsert("user_broker_credentials",
                                                    {"clerk_user_id": USER, "token_issued_at": issued.isoformat()})
    asyncio.run(go())


def test_restore_with_nothing_saved_is_a_404(app):
    assert app.post("/api/sharekhan/restore", headers=app.headers_a).status_code == 404


def test_restore_brings_back_keys_todays_token_and_customer_id(app):
    seed(app)
    body = app.post("/api/sharekhan/restore", headers=app.headers_a).json()
    assert body["restored"] == {"keys": True, "token": True}
    assert body["session"]["present"] and body["session"]["customerId"] == "777" and body["session"]["hasSecret"]
    # and the restored keys drive the login flow without retyping
    assert "api_key=SAVED-KEY" in app.get("/api/sharekhan/login-url", headers=app.headers_a).json()["url"]


def test_restore_refuses_a_token_from_an_earlier_day_but_still_restores_the_keys(app):
    seed(app, issued=datetime.now(timezone.utc) - timedelta(days=2))
    body = app.post("/api/sharekhan/restore", headers=app.headers_a).json()
    assert body["restored"] == {"keys": True, "token": False}
    assert body["session"]["present"] is False and body["session"]["configured"] is True
    assert "expired at midnight IST" in body["session"]["detail"]


def test_restore_with_keys_but_no_token_yet(app):
    seed(app, token=None)
    body = app.post("/api/sharekhan/restore", headers=app.headers_a).json()
    assert body["restored"] == {"keys": True, "token": False} and body["session"]["configured"] is True


def test_restore_reports_a_changed_encryption_key(make_client, keys):
    fake = FakeSupabase()
    first = make_client(supabase=fake, sharekhan=sharekhan_mock())
    import asyncio
    asyncio.run(first.app.state.credentials.save(USER, "K", SECRET, None))
    second = make_client(supabase=fake, encryption_key=__import__("app.storage.cipher", fromlist=["new_key"]).new_key(),
                         sharekhan=sharekhan_mock())
    response = second.post("/api/sharekhan/restore", headers=sign_in(second, keys, sub=USER))
    assert response.status_code == 500 and "APP_ENCRYPTION_KEY changed" in response.json()["message"]


def test_users_do_not_restore_each_others_credentials(app, keys):
    seed(app)
    other = sign_in(app, keys, sub="user_b")
    assert app.post("/api/sharekhan/restore", headers=other).status_code == 404


# ------------------------------------------------------------- secondary slot

def test_secondary_is_independent_and_persists_to_its_own_columns(app):
    fake: FakeSupabase = app.app.state.supabase
    app.post("/api/sharekhan/secondary/configure", headers=app.headers_a, json={"apiKey": "KEY2", "secretKey": SECRET})
    assert app.get("/api/sharekhan/secondary/status", headers=app.headers_a).json()["present"] is False
    assert app.get("/api/sharekhan/session", headers=app.headers_a).json()["configured"] is False   # primary untouched
    response = app.post("/api/sharekhan/secondary/connect", headers=app.headers_a, json={"requestToken": redirect_url()})
    assert response.json() == {"connected": True, "tokenSaved": True}
    row = fake.tables["user_broker_credentials"][USER]
    assert "access_token_2" in row and "access_token" not in row
    assert app.get("/api/sharekhan/secondary/status", headers=app.headers_a).json()["present"] is True
    assert app.get("/api/sharekhan/session", headers=app.headers_a).json()["present"] is False


def test_secondary_restore_uses_the_second_key_columns(app):
    import asyncio
    asyncio.run(app.app.state.credentials.save_secondary(USER, "KEY2", SECRET))
    asyncio.run(app.app.state.credentials.save_secondary_access_token(USER, "TOKEN-2"))
    body = app.post("/api/sharekhan/secondary/restore", headers=app.headers_a).json()
    assert body["restored"]["token"] is True
    assert app.app.state.broker2.api_key == "KEY2" and app.app.state.broker.api_key is None


# ------------------------------------------------------ instruments (public)

def test_instruments_and_scrip_codes_work_without_a_broker_session(app):
    """The master is public, so symbol lookup must not require a login."""
    symbols = app.get("/api/sharekhan/instruments?exchange=NC", headers=app.headers_a).json()
    assert symbols["RELIANCE"] == "2885" and symbols["M&M"] == "2031"
    got = app.post("/api/sharekhan/scrip-codes", headers=app.headers_a,
                   json={"symbols": ["RELIANCE", "M_M", "NOPE"], "exchange": "NC"}).json()
    assert got["resolved"] == {"RELIANCE": "2885", "M_M": "2031"} and got["missing"] == ["NOPE"]
    assert got["matchedViaAmpersand"] == {"M_M": "M&M"}
    via_get = app.get("/api/sharekhan/scrip-codes?symbols=TCS,%20RELIANCE&exchange=BC", headers=app.headers_a).json()
    assert via_get["resolved"] == {"TCS": "532540", "RELIANCE": "500325"}
    assert sum(1 for r in app.calls if r.url.path.endswith("/master/NC")) == 1, "the master must be cached"


def test_scrip_code_inputs_are_validated(app):
    assert app.post("/api/sharekhan/scrip-codes", headers=app.headers_a, json={"symbols": []}).status_code == 400
    assert app.get("/api/sharekhan/scrip-codes?symbols=,,", headers=app.headers_a).status_code == 400


# ------------------------------------------------------------------ live prices

def put_tick(app, key, ltp, close):
    """Inject a tick straight into the feed, as the WebSocket reader would."""
    app.app.state.feed.lanes[Lane.PRIMARY]._on_frame(json.dumps(
        {"data": {"exchangeCode": key[:2], "scripCode": int(key[2:]), "ltp": ltp, "close": close}}))


def test_watch_resolves_symbols_leases_them_and_returns_prices_by_symbol(app):
    first = app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["reliance", "TCS", "NOPE"]}).json()
    assert first["watching"] == 2 and first["prices"] == {}                       # subscribed, nothing ticked yet
    assert first["feed"]["leases"] == {"quotes": 2}
    put_tick(app, "NC2885", 2950.5, 2900.0)
    second = app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE", "TCS"]}).json()
    assert second["prices"]["RELIANCE"]["NC"]["ltp"] == 2950.5 and "TCS" not in second["prices"]
    assert second["prices"]["RELIANCE"]["NC"]["previousClose"] == 2900.0


def test_a_symbol_with_no_tick_shows_its_last_stored_bar_labelled_as_a_close(app):
    from datetime import datetime
    from app.market.candles import Candle

    async def last_bar(symbol):
        return Candle(datetime(2026, 9, 3, 15, 29), 10, 12, 9, 11.5, 100, 1)      # stored bars exist for TCS too
    app.app.state.history.last_bar = last_bar
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE", "TCS"]})
    put_tick(app, "NC11536", 3500.0, 3400.0)
    prices = app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE", "TCS"]}).json()["prices"]
    assert prices["RELIANCE"]["NC"] == {"ltp": 11.5, "open": 10, "high": 12, "low": 9, "source": "close",
                                        "asOf": "2026-09-03T15:29"}
    assert prices["TCS"]["NC"]["source"] == "live" and prices["TCS"]["NC"]["ltp"] == 3500.0     # a live tick is never replaced


def test_stored_fill_is_capped_and_never_for_bse(app):
    import app.api.live as live
    calls = []

    async def last_bar(symbol):
        calls.append(symbol)
        return None
    app.app.state.history.last_bar = last_bar
    original, live.MAX_FILLS = live.MAX_FILLS, 1
    try:
        app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE", "TCS"]})
    finally:
        live.MAX_FILLS = original
    assert calls == ["RELIANCE"]
    calls.clear()
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE"], "exchanges": ["BC"]})
    assert calls == []


def test_watch_can_ask_for_nse_and_bse_together(app):
    body = app.post("/api/live/watch", headers=app.headers_a,
                    json={"symbols": ["RELIANCE"], "exchanges": ["NC", "bc"]}).json()
    assert body["watching"] == 2
    assert sorted(app.app.state.feed.wanted()) == ["BC500325", "NC2885"]
    put_tick(app, "NC2885", 1.0, 1.0)
    app.app.state.feed.lanes[Lane.PRIMARY]._on_frame(json.dumps(
        {"data": {"exchangeCode": "BC", "scripCode": 500325, "ltp": 2.0, "close": 1.0}}))
    prices = app.post("/api/live/watch", headers=app.headers_a,
                      json={"symbols": ["RELIANCE"], "exchanges": ["NC", "BC"]}).json()["prices"]
    assert prices["RELIANCE"]["NC"]["ltp"] == 1.0 and prices["RELIANCE"]["BC"]["ltp"] == 2.0


def test_watch_ignores_junk_exchanges_and_defaults_to_nse(app):
    body = app.post("/api/live/watch", headers=app.headers_a,
                    json={"symbols": ["RELIANCE"], "exchanges": ["../x", "NCX", ""]}).json()
    assert body["watching"] == 1 and app.app.state.feed.wanted() == ["NC2885"]


def test_an_empty_watch_releases_the_lease(app):
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE"]})
    assert app.app.state.feed.wanted() == ["NC2885"]
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": []})
    assert app.app.state.feed.wanted() == []


def test_an_unreachable_master_degrades_to_no_prices_not_an_error(make_client, keys):
    client = make_client(sharekhan=lambda r: httpx.Response(500, text="down"))
    headers = sign_in(client, keys)
    body = client.post("/api/live/watch", headers=headers, json={"symbols": ["RELIANCE"]})
    assert body.status_code == 200 and body.json()["watching"] == 0


def test_watch_rejects_absurd_batches(app):
    assert app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["A"] * 1001}).status_code == 422


def test_bse_codes_prefer_the_company_table_and_survive_a_missing_database(app):
    class Db:
        def query(self, sql, params):
            assert "bse_scrip_code" in sql
            return [{"bse_scrip_code": "999999"}] if params == ("RELIANCE",) else []
    app.app.state.db = Db()
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE", "TCS"], "exchanges": ["BC"]})
    assert app.app.state.feed.wanted() == ["BC532540", "BC999999"]                 # TCS fell back to the master

    from app.db import DatabaseUnavailable
    class Down:
        def query(self, *a):
            raise DatabaseUnavailable("down")
    app.app.state.db = Down()
    app.app.state.resolver.cache.clear()
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE"], "exchanges": ["BC"]})
    assert app.app.state.feed.wanted() == ["BC500325"]


def test_live_status_and_sample_tick(app):
    for tick in TICKS[:1]:
        app.app.state.feed.lanes[Lane.PRIMARY]._on_frame(json.dumps({"data": tick}))
    status = app.get("/api/live/status", headers=app.headers_a).json()
    assert status["ticksReceived"] == 1 and status["sampleTick"]["scripCode"] == TICKS[0]["scripCode"]
    assert set(status["lanes"]) == {"primary", "secondary"} and status["connected"] is False


def test_feed_never_connects_without_a_session_so_tests_cannot_touch_the_network(app):
    app.post("/api/live/watch", headers=app.headers_a, json={"symbols": ["RELIANCE"]})
    status = app.get("/api/live/status", headers=app.headers_a).json()
    assert status["connected"] is False and status["routing"]["note"] == "No session is connected."


def test_health_still_answers_with_the_broker_pieces_wired(app):
    assert app.get("/api/health").json()["status"] == "ok"
