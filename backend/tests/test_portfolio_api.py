"""Holdings, positions, the company list and public config."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.api.portfolio import array_in
from app.db import DatabaseUnavailable
from tests.conftest import sign_in

USER = "user_a"
HOLDINGS = {"status": 200, "message": "holdings", "data": [
    {"scripName": "RELIANCE", "exchange": "NSE", "aval": 10, "avgPrice": 1200.5},
    {"scripName": "TCS", "exchange": "BSE", "aval": 3, "avgPrice": 3400.0}]}


def broker_mock(holdings=HOLDINGS, positions=None, calls=None, empty=False, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        if request.url.path.startswith("/skapi/services/holdings/"):
            return httpx.Response(status, content=b"" if empty else json.dumps(holdings).encode())
        if request.url.path.startswith("/skapi/services/trades/"):
            return httpx.Response(200, json=positions or {"message": "positions", "data": {"net": [{"symbol": "INFY", "qty": 5}]}})
        raise AssertionError(f"unexpected {request.url}")
    return handler


@pytest.fixture
def app(make_client, keys):
    calls = []
    client = make_client(sharekhan=broker_mock(calls=calls))
    client.calls = calls
    client.h = sign_in(client, keys, sub=USER)
    return client


def connect_broker(client, customer="4321"):
    session = client.app.state.broker
    session.configure("KEY", "S" * 32)
    session.restore(api_key=None, secret_key=None, access_token="TOKEN", issued_at=None)
    session.set_customer_id(customer)


# ================================================================== rows

def test_array_in_finds_the_first_list_of_objects_anywhere():
    row = {"a": 1}
    assert array_in({"data": [row]}) == [row]
    assert array_in({"status": 1, "result": {"nested": {"rows": [row]}}}) == [row]
    assert array_in({"x": [1, 2], "y": [row]}) == [row]
    assert array_in({"x": [], "y": "z"}) is None and array_in([row]) is None and array_in(None) is None


# ============================================================ holdings etc.

def test_portfolio_endpoints_need_a_session(app):
    for url in ("/api/portfolio/holdings", "/api/portfolio/positions", "/api/companies"):
        assert app.get(url).status_code == 401
    assert not app.calls


def test_holdings_are_returned_with_the_customer_id(app):
    connect_broker(app)
    body = app.get("/api/portfolio/holdings", headers=app.h).json()
    assert body["customerId"] == "4321" and body["apiMessage"] == "holdings"
    assert [r["scripName"] for r in body["rows"]] == ["RELIANCE", "TCS"]
    request = app.calls[0]
    assert request.url.path == "/skapi/services/holdings/4321" and request.headers["access-token"] == "TOKEN"


def test_positions_come_from_the_trades_route_and_nested_rows_are_found(app):
    connect_broker(app)
    body = app.get("/api/portfolio/positions", headers=app.h).json()
    assert body["rows"] == [{"symbol": "INFY", "qty": 5}]
    assert app.calls[-1].url.path == "/skapi/services/trades/4321"


def test_an_empty_broker_body_means_nothing_to_show(make_client, keys):
    client = make_client(sharekhan=broker_mock(empty=True))
    headers = sign_in(client, keys)
    connect_broker(client)
    body = client.get("/api/portfolio/holdings", headers=headers).json()
    assert body["rows"] == [] and "nothing to show" in body["note"]


def test_no_api_key_says_to_configure(app):
    body = app.get("/api/portfolio/holdings", headers=app.h)
    assert body.status_code == 428 and body.json()["code"] == "broker_not_configured"


def test_a_missing_customer_id_says_exactly_what_to_do(app):
    connect_broker(app, customer="")
    response = app.get("/api/portfolio/holdings", headers=app.h)
    assert response.status_code == 428 and response.json()["code"] == "customer_id_missing"
    assert "customer id" in response.json()["message"] and not app.calls


def test_an_expired_token_is_reported_as_not_connected_without_calling_the_broker(app):
    connect_broker(app)
    session = app.app.state.broker
    session.restore(api_key=None, secret_key=None, access_token="OLD",
                    issued_at=datetime.now(timezone.utc) - timedelta(days=2))
    response = app.get("/api/portfolio/holdings", headers=app.h)
    assert response.status_code == 428 and response.json()["code"] == "broker_not_connected" and not app.calls


def test_a_rejected_token_is_a_502_with_a_code_the_ui_can_branch_on(make_client, keys):
    client = make_client(sharekhan=broker_mock(status=302))
    headers = sign_in(client, keys)
    connect_broker(client)
    response = client.get("/api/portfolio/holdings", headers=headers)
    assert response.status_code == 502 and response.json()["code"] == "broker_token_rejected"


# ============================================================== companies

class Db:
    def __init__(self, rows=None, error=None):
        self.rows, self.error, self.sql = rows, error, None

    def query(self, sql, params=None):
        self.sql = sql
        if self.error:
            raise self.error
        return self.rows


def test_companies_are_listed_sorted_with_missing_fields_as_null(app):
    app.app.state.db = Db([
        {"symbol": "360ONE", "company_name": None, "sector": "Financial Services", "industry": "Capital Markets"},
        {"symbol": "20MICRONS", "company_name": "20 MICRONS LTD", "sector": "", "industry": None}])
    body = app.get("/api/companies", headers=app.h).json()
    assert body["count"] == 2 and "ORDER BY symbol" in app.app.state.db.sql
    assert body["companies"][0] == {"symbol": "360ONE", "name": None, "sector": "Financial Services", "industry": "Capital Markets"}
    assert body["companies"][1] == {"symbol": "20MICRONS", "name": "20 MICRONS LTD", "sector": None, "industry": None}


def test_a_down_database_is_an_explained_503(app):
    app.app.state.db = Db(error=DatabaseUnavailable("down"))
    response = app.get("/api/companies", headers=app.h)
    assert response.status_code == 503 and response.json()["code"] == "database_unavailable"
    assert "company table" in response.json()["message"]


# ================================================================== config

def test_config_is_public_and_carries_only_the_publishable_key(app):
    body = app.get("/api/config").json()
    assert body["clerkPublishableKey"].startswith("pk_") and body["app"] == "StockPulse"
    assert "secret" not in json.dumps(body).lower() and set(body) == {"clerkPublishableKey", "app"}
