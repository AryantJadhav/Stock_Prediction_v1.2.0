"""The prediction proxy: auth, validation, honest unavailability, passthrough of the model's own
reasons, and stripping the embedding before it reaches the browser."""
import json

import httpx
import pytest

from app.prediction.client import PredictionClient
from tests.conftest import sign_in

USER = "user_a"

PREDICTION = {
    "symbol": "RELIANCE", "timeframe": "15m", "window_end": "2026-09-21T15:15:00", "bars_used": 60,
    "bars_available": 400, "last_close": 2950.5, "pattern": "none", "pattern_reason": "",
    "horizon_bars": 3, "direction": "UP", "confidence": 0.62,
    "probabilities": {"DOWN": 0.18, "NO_TRADE": 0.2, "UP": 0.62}, "confidence_calibrated": False,
    "experiment": "test_experiment", "generated_at": "2026-09-21T15:16:00",
    "embedding": [0.1, 0.2, 0.3],
}


def model_service(responses=None, default=None):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        key = request.url.path
        found = (responses or {}).get(key)
        if found is None and default is not None:
            found = default(request)
        if found is None:
            raise AssertionError(f"unexpected call to the model service: {request.url}")
        if isinstance(found, tuple):
            status, body = found
            return httpx.Response(status, content=json.dumps(body).encode())
        return httpx.Response(200, content=json.dumps(found).encode())

    return calls, handler


@pytest.fixture
def app(make_client, keys):
    client = make_client()
    client.h = sign_in(client, keys, sub=USER)
    return client


def wire(client, responses=None, default=None, base="http://model.test"):
    calls, handler = model_service(responses, default)
    client.app.state.prediction = PredictionClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), base)
    return calls


# ------------------------------------------------------------------------ auth

@pytest.mark.parametrize("url", ["/api/prediction/status", "/api/prediction?symbol=RELIANCE", "/api/prediction/symbols",
                                 "/api/prediction/pnl"])
def test_both_routes_need_a_session(app, url):
    assert app.get(url).status_code == 401


# ---------------------------------------------------------------------- status

def test_status_reports_a_healthy_service(app):
    wire(app, {"/health": {"status": "ok", "experiment": "test_experiment"}})
    body = app.get("/api/prediction/status", headers=app.h).json()
    assert body == {"serviceUrl": "http://model.test", "available": True,
                    "detail": {"status": "ok", "experiment": "test_experiment"}}


def test_status_never_raises_when_the_service_is_unreachable(app):
    app.app.state.prediction = PredictionClient(
        httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")))),
        "http://127.0.0.1:1")
    response = app.get("/api/prediction/status", headers=app.h)
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False and "Not reachable" in body["detail"] and "127.0.0.1:1" in body["detail"]


def test_status_reports_an_unhealthy_response(app):
    wire(app, {"/health": (503, {"error": "loading"})})
    body = app.get("/api/prediction/status", headers=app.h).json()
    assert body["available"] is False and "503" in body["detail"]


# --------------------------------------------------------------------- predict

def test_a_successful_prediction_has_the_embedding_stripped(app):
    calls = wire(app, {"/predict": PREDICTION})
    body = app.get("/api/prediction?symbol=reliance&timeframe=15m", headers=app.h).json()
    assert "embedding" not in body
    assert body["direction"] == "UP" and body["confidence"] == 0.62 and body["confidence_calibrated"] is False
    assert body["probabilities"] == {"DOWN": 0.18, "NO_TRADE": 0.2, "UP": 0.62}
    request = calls[0]
    assert request.url.params["symbol"] == "RELIANCE" and request.url.params["timeframe"] == "15m"
    assert "asOf" not in request.url.params


def test_symbol_is_upper_cased_before_it_reaches_the_model(app):
    wire(app, {"/predict": PREDICTION})
    assert app.get("/api/prediction?symbol=reliance", headers=app.h).status_code == 200


def test_the_timeframe_defaults_to_15m(app):
    calls = wire(app, {"/predict": PREDICTION})
    app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert calls[0].url.params["timeframe"] == "15m"


def test_the_period_defaults_to_short_term(app):
    calls = wire(app, {"/predict": PREDICTION})
    app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert calls[0].url.params["period"] == "short"


@pytest.mark.parametrize("period", ["intraday_5m", "intraday_15m", "intraday_45m", "intraday", "short", "long"])
def test_each_period_is_forwarded_to_the_model(app, period):
    calls = wire(app, {"/predict": PREDICTION})
    assert app.get(f"/api/prediction?symbol=RELIANCE&period={period}", headers=app.h).status_code == 200
    assert calls[0].url.params["period"] == period


@pytest.mark.parametrize("bad", ["", "medium", "LONG", "short ", "intraday_1h", "intraday_5"])
def test_an_unknown_period_is_refused(app, bad):
    calls = wire(app, {"/predict": PREDICTION})
    response = app.get(f"/api/prediction?symbol=RELIANCE&period={bad}", headers=app.h)
    assert response.status_code == 400 and calls == []


def test_as_of_is_forwarded_when_given(app):
    calls = wire(app, {"/predict": PREDICTION})
    app.get("/api/prediction?symbol=RELIANCE&asOf=2026-09-01T10:00:00", headers=app.h)
    assert calls[0].url.params["asOf"] == "2026-09-01T10:00:00"


@pytest.mark.parametrize("bad", ["../x", "a b", "x;drop", "x" * 40])
def test_a_hostile_symbol_never_reaches_the_model(app, bad):
    calls = wire(app, {"/predict": PREDICTION})
    response = app.get(f"/api/prediction?symbol={bad}", headers=app.h)
    assert response.status_code == 400 and calls == []


@pytest.mark.parametrize("bad", ["2m", "hour", "", "1d ", "DAILY"])
def test_an_unsupported_timeframe_is_refused(app, bad):
    calls = wire(app, {"/predict": PREDICTION})
    response = app.get(f"/api/prediction?symbol=RELIANCE&timeframe={bad}", headers=app.h)
    assert response.status_code == 400 and calls == []


def test_the_models_own_reason_is_passed_through_at_its_own_status(app):
    wire(app, {"/predict": (422, {"error": "RELIANCE 15m: need 60 bars, have 12", "reason": "insufficient_data"})})
    response = app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert response.status_code == 422
    assert response.json() == {"message": "RELIANCE 15m: need 60 bars, have 12", "status": 422,
                               "code": "insufficient_data"}


def test_a_missing_model_is_reported_as_the_model_says_it(app):
    wire(app, {"/predict": (404, {"error": "no trained model for 45m", "reason": "model_missing"})})
    response = app.get("/api/prediction?symbol=RELIANCE&timeframe=45m", headers=app.h)
    assert response.status_code == 404 and response.json()["code"] == "model_missing"


def test_an_unreachable_service_is_a_503_naming_the_reason(app):
    app.app.state.prediction = PredictionClient(
        httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")))),
        "http://127.0.0.1:1")
    response = app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert response.status_code == 503 and response.json()["code"] == "prediction_service_unreachable"
    assert "127.0.0.1:1" in response.json()["message"]


def test_a_non_json_body_is_reported_not_crashed_on(app):
    def handler(request):
        return httpx.Response(200, content=b"not json")
    app.app.state.prediction = PredictionClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "http://model.test")
    response = app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert response.status_code == 502 and response.json()["code"] == "prediction_bad_response"


def test_a_json_array_is_not_mistaken_for_a_prediction(app):
    def handler(request):
        return httpx.Response(200, content=b"[1, 2, 3]")
    app.app.state.prediction = PredictionClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)), "http://model.test")
    response = app.get("/api/prediction?symbol=RELIANCE", headers=app.h)
    assert response.status_code == 502


def test_a_prediction_with_no_embedding_field_is_still_returned(app):
    wire(app, {"/predict": {k: v for k, v in PREDICTION.items() if k != "embedding"}})
    body = app.get("/api/prediction?symbol=RELIANCE", headers=app.h).json()
    assert body["direction"] == "UP" and "embedding" not in body


# --------------------------------------------------------------------- symbols

def test_covered_symbols_are_passed_through(app):
    wire(app, {"/symbols": {"symbols": ["M&M", "RELIANCE"]}})
    assert app.get("/api/prediction/symbols", headers=app.h).json() == {"symbols": ["M&M", "RELIANCE"]}


@pytest.mark.parametrize("answer", [(404, {"error": "not found"}), {"other": 1}])
def test_covered_symbols_are_null_when_the_service_cannot_say(app, answer):
    wire(app, {"/symbols": answer})
    assert app.get("/api/prediction/symbols", headers=app.h).json() == {"symbols": None}


def test_covered_symbols_are_null_when_the_service_is_down(app):
    def down(request):
        raise httpx.ConnectError("refused")
    wire(app, default=down)
    assert app.get("/api/prediction/symbols", headers=app.h).json() == {"symbols": None}


# ------------------------------------------------------------------------- pnl

PNL = {"horizon": "5m", "fund": 100000.0, "day": "2026-10-23", "today": True,
       "accounts": {"no_cost": {"value": 100250.0}}}


def test_the_paper_account_is_passed_through(app):
    calls = wire(app, {"/pnl": PNL})
    response = app.get("/api/prediction/pnl", headers=app.h)
    assert response.status_code == 200 and response.json() == PNL
    assert calls[0].url.path == "/pnl"


def test_no_paper_trading_yet_is_reported_as_the_service_says_it(app):
    wire(app, {"/pnl": (404, {"error": "No live paper trading yet.", "reason": "no_data"})})
    response = app.get("/api/prediction/pnl", headers=app.h)
    assert response.status_code == 404
    assert response.json() == {"message": "No live paper trading yet.", "status": 404, "code": "no_data"}


def test_the_paper_account_with_the_service_down_is_a_503(app):
    app.app.state.prediction = PredictionClient(
        httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")))),
        "http://127.0.0.1:1")
    response = app.get("/api/prediction/pnl", headers=app.h)
    assert response.status_code == 503 and response.json()["code"] == "prediction_service_unreachable"
