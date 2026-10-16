"""The step-5 HTTP surface: auth, the 428 guard, validation, start races, progress."""
import asyncio
import time
from datetime import datetime

import pytest

from app.broker.instruments import InstrumentMaster
from app.ingest.historical import HistoricalIngest
from app.ingest.probe import IntervalProbe
from app.ingest.universe import Universe
from tests.conftest import sign_in
from tests.ingest_fakes import Broker, FakeStore, bar_rows, creds

USER = "user_a"
NC_MASTER = {"data": [
    {"tradingSymbol": "AAA", "companyName": "Alpha Ltd", "isinCode": "INE001A01011", "instType": "EQ", "scripCode": 11, "industry": "Steel"},
    {"tradingSymbol": "BBB", "companyName": "Beta ETF", "isinCode": "INF001A01011", "instType": "EQ", "scripCode": 12},
    {"tradingSymbol": "HELD", "companyName": "Held Co", "isinCode": "INE002A01011", "instType": "EQ", "scripCode": 13},
    {"tradingSymbol": "NIFTY", "groupName": "Broad Market Indices", "instType": "EQ", "scripCode": 999}]}


class FakeUniverseDb:
    def __init__(self):
        self.executed = []
        self.companies = ["HELD"]
        self.table_rows: dict[str, int] = {}          # table name -> rows; absent = no table at all

    def query(self, sql, params=None):
        if "FROM information_schema.tables" in sql:
            return [{"tname": t, "trows": r} for t, r in self.table_rows.items()]
        if "FROM company" in sql and "COUNT" in sql:
            return [{"n": len(self.companies)}]
        if "SELECT symbol FROM company" in sql:
            return [{"symbol": s} for s in self.companies]
        raise AssertionError(sql)

    def execute(self, sql, params=None):
        self.executed.append((sql.split()[0], params))
        if sql.startswith("INSERT INTO company"):
            self.companies.append(params[0])
        elif sql.startswith("DELETE FROM company"):
            self.companies.remove(params[0])
        return 1


@pytest.fixture
def app(make_client, keys):
    broker = Broker(default=lambda ex, s, i: {"data": bar_rows("21/9/2026", ["9:15:0", "9:16:0"])})

    def master(request):
        if request.url.path == "/skapi/services/master/NC":
            return __import__("httpx").Response(200, json=NC_MASTER)
        return broker.transport().handle_request(request)

    client = make_client(sharekhan=master)
    client.h = sign_in(client, keys, sub=USER)
    client.broker = broker
    state = client.app.state
    state.store = FakeStore()
    state.probe = IntervalProbe(state.sharekhan, state.store, lambda: creds())
    state.ingest = HistoricalIngest(client=state.sharekhan, store=state.store, probe=state.probe, credentials=lambda: creds(),
                                    masters=state.instruments.rows, query=lambda sql: [{"company_id": 1, "symbol": "AAA", "scrip_code": "11"}],
                                    now=lambda: datetime(2026, 9, 21, 16, 0), equity_delay=0, macro_delay=0)
    client.udb = FakeUniverseDb()
    state.universe = Universe(state.store, client.udb)
    return client


def connect(client):
    session = client.app.state.broker
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token="TOKEN", issued_at=None)


def wait_for(client, url, predicate, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(url, headers=client.h).json()
        if predicate(body):
            return body
        time.sleep(0.02)
    raise AssertionError(f"timed out; last={body}")


ROUTES = [("post", "/api/ingest/probe-interval"), ("get", "/api/ingest/interval"), ("post", "/api/ingest/historical"),
          ("get", "/api/ingest/progress"), ("get", "/api/ingest/coverage"), ("post", "/api/macro/refresh"),
          ("get", "/api/macro/instruments"), ("get", "/api/macro/probe?exchange=MX&scrip=1"),
          ("post", "/api/macro/download"), ("get", "/api/macro/progress"), ("post", "/api/universe/scan"),
          ("post", "/api/universe/add"), ("get", "/api/universe/coverage"), ("post", "/api/universe/remove-empty"),
          ("get", "/api/session/status"),
          ("get", "/api/session/watch"), ("post", "/api/session/watch"), ("post", "/api/session/consolidate")]


@pytest.mark.parametrize("method, url", ROUTES)
def test_every_route_needs_a_session(app, method, url):
    assert getattr(app, method)(url).status_code == 401


@pytest.mark.parametrize("method, url", [
    ("post", "/api/ingest/probe-interval"), ("post", "/api/ingest/historical"), ("post", "/api/macro/download"),
    ("get", "/api/macro/probe?exchange=MX&scrip=1")])
def test_routes_that_spend_broker_calls_say_to_connect_first(app, method, url):
    response = getattr(app, method)(url, headers=app.h)
    assert response.status_code == 428 and response.json()["code"] == "broker_not_connected"
    assert app.broker.calls == []


def test_a_stale_token_counts_as_not_connected(app):
    from datetime import timedelta, timezone
    session = app.app.state.broker
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token="OLD",
                    issued_at=datetime.now(timezone.utc) - timedelta(days=2))
    assert app.post("/api/ingest/historical", headers=app.h).status_code == 428


# ----------------------------------------------------------- download

def test_a_download_starts_reports_progress_and_finishes(app):
    connect(app)
    started = app.post("/api/ingest/historical?interval=1minute", headers=app.h)
    assert started.status_code == 200 and started.json() == {"started": True, "interval": "1minute"}
    done = wait_for(app, "/api/ingest/progress", lambda b: not b["running"])
    assert done["phase"] == "done" and done["totalSymbols"] == 1 and done["inserted"] >= 2
    assert set(app.app.state.store.tables) >= {"aaa"}


def test_a_second_download_while_one_runs_is_a_409(app):
    connect(app)
    app.app.state.ingest.equity.progress.running = True
    response = app.post("/api/ingest/historical?interval=1minute", headers=app.h)
    assert response.status_code == 409 and response.json()["code"] == "already_running"


def test_progress_is_idle_before_any_run(app):
    body = app.get("/api/ingest/progress", headers=app.h).json()
    assert body["running"] is False and body["phase"] == "idle" and body["failures"] == []


@pytest.mark.parametrize("bad", ["1min; DROP", "a b", "../x", "x" * 30])
def test_a_hostile_interval_is_refused(app, bad):
    connect(app)
    assert app.post("/api/ingest/historical", params={"interval": bad}, headers=app.h).status_code == 400
    assert app.broker.calls == []


def test_the_stored_interval_is_readable(app):
    assert app.get("/api/ingest/interval", headers=app.h).json() == {"interval": "", "discovered": False}
    app.app.state.store.settings["interval"] = "1minute"
    assert app.get("/api/ingest/interval", headers=app.h).json() == {"interval": "1minute", "discovered": True}


def test_probe_interval_reports_every_attempt_and_remembers_the_winner(app):
    connect(app)
    body = app.post("/api/ingest/probe-interval", headers=app.h).json()
    assert body["chosen"] == "1minute" and body["warning"] is None
    assert [a["interval"] for a in body["attempts"]] == ["daily", "1minute"]        # control first, stops at the first hit
    assert body["attempts"][1]["intraday"] is True and body["attempts"][1]["bars"] == 2
    assert app.get("/api/ingest/interval", headers=app.h).json() == {"interval": "1minute", "discovered": True}


def test_probe_interval_with_no_intraday_says_what_each_candidate_returned(app):
    connect(app)
    app.broker.default = lambda ex, s, i: {"data": bar_rows("1/9/2026", ["00:00:00"])} if i == "daily" else 400
    body = app.post("/api/ingest/probe-interval", headers=app.h).json()
    assert body["chosen"] is None and "no candidate returned bars with a time of day" in body["warning"]
    assert body["attempts"][1]["error"] and len(body["attempts"]) == 16


# ----------------------------------------------------------------- macro

def test_macro_download_needs_an_established_interval(app):
    connect(app)
    response = app.post("/api/macro/download", headers=app.h)
    assert response.status_code == 409 and response.json()["code"] == "no_interval"


def test_macro_probe_validates_and_reports_one_instrument(app):
    connect(app)
    assert app.get("/api/macro/probe?exchange=mx1&scrip=1&interval=1minute", headers=app.h).status_code == 400
    assert app.get("/api/macro/probe?exchange=MX&scrip=abc&interval=1minute", headers=app.h).status_code == 400
    assert app.get("/api/macro/probe?exchange=MX&scrip=1", headers=app.h).status_code == 409       # no interval yet
    body = app.get("/api/macro/probe?exchange=mx&scrip=483079&interval=1minute", headers=app.h).json()
    assert body["exchange"] == "MX" and body["bars"] == 2 and body["intraday"] is True and body["first"].startswith("2026-09-21T09:15")
    assert app.broker.calls[-1] == ("MX", "483079", "1minute")


def test_macro_probe_explains_an_empty_body(app):
    connect(app)
    app.broker.default = lambda *a: None
    body = app.get("/api/macro/probe?exchange=RN&scrip=1&interval=1minute", headers=app.h).json()
    assert body["bars"] == 0 and "no trades" in body["note"]


def test_macro_registry_is_empty_before_a_refresh(app):
    body = app.get("/api/macro/instruments", headers=app.h).json()
    assert body["count"] == 0 and body["instruments"] == []
    assert app.get("/api/macro/progress", headers=app.h).json()["phase"] == "idle"


# -------------------------------------------------------------- universe

def test_scan_classifies_the_live_master_and_writes_nothing(app):
    body = app.post("/api/universe/scan", headers=app.h).json()
    assert body["candidates"] == 1 and body["sample"][0]["symbol"] == "AAA" and body["sample"][0]["industry"] == "Steel"
    assert body["excludedByReason"] == {"already_held": 1, "fund_isin": 1, "index": 1}
    assert app.udb.executed == []


def test_add_rescans_on_the_server_and_takes_no_symbols_from_the_client(app):
    response = app.post("/api/universe/add", headers=app.h, json={"symbols": ["EVIL"], "candidates": [{"symbol": "EVIL"}]})
    assert response.status_code == 200
    body = response.json()
    assert body["inserted"] == 1 and body["tablesCreated"] == 1 and body["companyTotal"] == 2
    assert [p[1][0] for p in app.udb.executed if p[0] == "INSERT"] == ["AAA"]
    assert "aaa" in app.app.state.store.tables
    again = app.post("/api/universe/add", headers=app.h).json()
    assert again["inserted"] == 0                                   # already held now


def test_add_limit_is_bounded(app):
    assert app.post("/api/universe/add?limit=-1", headers=app.h).status_code == 422
    assert app.post("/api/universe/add?limit=99999", headers=app.h).status_code == 422


def test_remove_empty_drops_only_companies_with_no_rows(app):
    app.udb.companies = ["HELD", "EMPTY", "GONE"]
    app.udb.table_rows = {"held": 100}          # "empty" has a table with 0 rows; "gone" has none at all
    app.udb.table_rows["empty"] = 0
    body = app.post("/api/universe/remove-empty", headers=app.h).json()
    assert body == {"removed": 2, "removedSample": ["EMPTY", "GONE"], "tablesDropped": 1, "companyTotal": 1}
    assert app.udb.companies == ["HELD"]
    dropped = [p[1] for p in app.udb.executed if p[0] == "DROP"]
    assert len(dropped) == 1                     # only the one that actually had an (empty) table


def test_remove_empty_touches_nothing_when_everything_has_data(app):
    app.udb.companies = ["HELD"]
    app.udb.table_rows = {"held": 5}
    body = app.post("/api/universe/remove-empty", headers=app.h).json()
    assert body == {"removed": 0, "removedSample": [], "tablesDropped": 0, "companyTotal": 1}
    assert not any(p[0] in ("DELETE", "DROP") for p in app.udb.executed)


# ---------------------------------------------------------------- session

class FakeRecorder:
    def __init__(self):
        self.chosen = []
        self.unresolved = []
        self.fail = None

    def symbols(self):
        return sorted(self.chosen)

    async def set_symbols(self, symbols):
        if self.fail:
            raise self.fail
        self.chosen = [s.upper() for s in symbols]
        return {"recording": self.symbols(), "unresolved": []}

    def status(self):
        return {"recording": self.symbols(), "unresolved": [], "pendingBars": 0, "barsWritten": 0,
                "barsDropped": 0, "lastError": None, "running": True}

    async def stop(self):
        pass


def test_session_status_reports_clock_buffer_and_reconciliation(app):
    app.app.state.recorder = FakeRecorder()
    body = app.get("/api/session/status", headers=app.h).json()
    assert body["clock"]["state"] in ("BEFORE_OPEN", "OPEN", "CLOSING", "CLOSED", "HOLIDAY")
    assert body["dataSource"] in ("live", "Stock_market_new_data") and body["buffer"]["bars"] == 0
    assert body["reconciliation"]["doneToday"] in (True, False)


def test_watch_validates_symbols_and_delegates(app):
    app.app.state.recorder = FakeRecorder()
    ok = app.post("/api/session/watch", headers=app.h, json={"symbols": ["reliance", "M&M"]})
    assert ok.status_code == 200 and ok.json()["recording"] == ["M&M", "RELIANCE"]
    assert app.get("/api/session/watch", headers=app.h).json()["recording"] == ["M&M", "RELIANCE"]
    for bad in (["ok", "a b"], ["x;y"], [""], ["z" * 40]):
        assert app.post("/api/session/watch", headers=app.h, json={"symbols": bad}).status_code == 400
    assert app.post("/api/session/watch", headers=app.h, json={"symbols": [f"S{i}" for i in range(1001)]}).status_code == 422


def test_watch_reports_limits_and_database_outages(app):
    from app.db import DatabaseUnavailable
    rec = app.app.state.recorder = FakeRecorder()
    rec.fail = ValueError("At most 500 symbols can be recorded")
    assert app.post("/api/session/watch", headers=app.h, json={"symbols": ["A"]}).status_code == 400
    rec.fail = DatabaseUnavailable("down")
    assert app.post("/api/session/watch", headers=app.h, json={"symbols": ["A"]}).json()["code"] == "database_unavailable"


def test_consolidate_validates_the_date_and_runs_the_reconciler(app):
    calls = []

    class Reconciler:
        def status(self):
            return {"doneToday": False, "lastReport": None}

        async def stop(self):
            pass

        async def run_and_write(self, day):
            calls.append(day)
            return {"date": day.isoformat(), "status": "nothing_buffered"}

    app.app.state.reconciler = Reconciler()
    assert app.post("/api/session/consolidate?date=nonsense", headers=app.h).status_code == 400
    assert app.post("/api/session/consolidate?date=2999-01-01", headers=app.h).status_code == 400
    assert app.post("/api/session/consolidate?date=2026-09-18", headers=app.h).json()["status"] == "nothing_buffered"
    assert app.post("/api/session/consolidate", headers=app.h).status_code == 200
    assert calls[0].isoformat() == "2026-09-18" and len(calls) == 2
