import base64
from datetime import datetime, timedelta

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.broker.handshake import NONCE
from app.broker.session import (IST, BrokerSession, extract_access_token, extract_customer_id,
                                parse_issued_at)
from app.errors import AppError

SECRET = "0123456789abcdef0123456789abcdef"


class Clock:
    def __init__(self, at="2026-09-21 10:00:00"):
        self.now = datetime.fromisoformat(at).replace(tzinfo=IST)

    def __call__(self):
        return self.now


def redirect(plain="REQ1|987654") -> str:
    return "http://127.0.0.1/?RequestToken=" + base64.urlsafe_b64encode(
        AESGCM(SECRET.encode()).encrypt(NONCE, plain.encode(), None)).decode() + "&state=12345"


class FakeClient:
    def __init__(self, response):
        self.response, self.sent = response, None

    async def access_token(self, **kwargs):
        self.sent = kwargs
        return self.response


def armed(clock=None, **kw) -> BrokerSession:
    session = BrokerSession(clock=clock or Clock(), **kw)
    session.configure("KEY", SECRET)
    return session


# -------------------------------------------------------------------- status

def test_not_connected():
    status = BrokerSession(clock=Clock()).status()
    assert status["present"] is False and "Not connected" in status["detail"]


def test_active_token_reports_time_left_until_ist_midnight():
    clock = Clock("2026-09-21 20:30:00")
    session = armed(clock)
    session.restore(api_key=None, secret_key=None, access_token="T", issued_at=clock())
    status = session.status()
    assert status["present"] and not status["expiredLikely"]
    assert status["minutesRemaining"] == 210 and "3h 30m left" in status["detail"]
    assert session.usable


def test_a_token_dies_at_midnight_ist_not_after_a_fixed_lifetime():
    clock = Clock("2026-09-21 23:58:00")
    session = armed(clock)
    session.restore(api_key=None, secret_key=None, access_token="T", issued_at=clock())
    assert session.usable and session.status()["minutesRemaining"] == 2
    clock.now += timedelta(minutes=3)                          # 00:01 next day
    status = session.status()
    assert status["expiredLikely"] is True and "2026-09-21" in status["detail"] and not session.usable


def test_a_token_from_early_morning_is_still_good_that_evening():
    clock = Clock("2026-09-21 00:05:00")
    session = armed(clock)
    session.restore(api_key=None, secret_key=None, access_token="T", issued_at=clock())
    clock.now += timedelta(hours=23, minutes=50)
    assert session.usable


def test_the_day_boundary_is_india_time_not_utc():
    # 2026-09-21 19:00 UTC is already 00:30 IST on the 22nd.
    session = armed(Clock("2026-09-22 00:30:00"))
    utc_evening = datetime.fromisoformat("2026-09-21T19:00:00+00:00")     # == 00:30 IST on the 22nd
    assert session.token_is_from_today(utc_evening) is True
    assert session.token_is_from_today(datetime.fromisoformat("2026-09-21T17:00:00+00:00")) is False  # 22:30 IST, the 21st


def test_a_restored_stale_token_does_not_look_fresh():
    clock = Clock("2026-09-22 09:00:00")
    session = armed(clock)
    session.restore(api_key=None, secret_key=None, access_token="OLD", issued_at=clock() - timedelta(days=1))
    assert session.status()["expiredLikely"] and not session.usable
    assert session.credentials().access_token is None          # a dead token is never sent


def test_restore_without_issue_time_assumes_now():
    clock = Clock()
    session = BrokerSession(clock=clock)
    session.restore(api_key="K", secret_key=None, access_token="T", issued_at=None)
    assert session.issued_at == clock()


def test_parse_issued_at():
    assert parse_issued_at("2026-09-21T04:30:00+00:00").astimezone(IST).hour == 10
    assert parse_issued_at("2026-09-21T04:30:00Z").tzinfo is not None
    assert parse_issued_at("2026-09-21T10:00:00").tzinfo is not None      # naive is read as UTC
    assert parse_issued_at("garbage") is None and parse_issued_at(None) is None


# ---------------------------------------------------------------- configure

def test_blank_secret_keeps_the_one_already_held():
    session = armed()
    session.configure("NEWKEY", "")
    session.configure("NEWKEY2", None)
    assert session.api_key == "NEWKEY2" and session.secret_key == SECRET


def test_configured_customer_id_is_only_a_fallback():
    assert BrokerSession(customer_id=" 555 ").customer_id == "555"


def test_login_url_needs_a_key_and_honours_vendor_and_version():
    with pytest.raises(AppError) as error:
        BrokerSession().login_url()
    assert error.value.status == 428 and error.value.code == "broker_not_configured"
    url = armed(vendor_key="V", version_id="1005").login_url()
    assert "vendor_key=V" in url and "version_id=1005" in url and "state=12345" in url


# ------------------------------------------------------------------ connect

async def test_connect_success_holds_the_token_and_captures_the_customer_id():
    session, client = armed(), FakeClient({"status": 200, "data": {"token": "ACCESS", "customerId": 987654}})
    await session.connect(client, redirect())
    assert session.access_token == "ACCESS" and session.usable and session.customer_id == "987654"
    assert client.sent["api_key"] == "KEY" and client.sent["state"] == 12345


async def test_the_handshake_alphabet_follows_whether_a_version_id_is_configured():
    versioned, client_v = armed(version_id="1005"), FakeClient({"accessToken": "A"})
    plain, client_p = armed(), FakeClient({"accessToken": "A"})
    await versioned.connect(client_v, redirect())
    await plain.connect(client_p, redirect())
    assert "=" not in client_v.sent["session_token"] and client_v.sent["version_id"] == "1005"
    assert client_p.sent["version_id"] is None
    assert base64.b64decode(client_p.sent["session_token"])            # standard, padded alphabet


async def test_connect_accepts_a_bare_token_too():
    session = armed()
    bare = redirect().split("RequestToken=")[1].split("&")[0]
    await session.connect(FakeClient({"accessToken": "A"}), bare)
    assert session.access_token == "A"


async def test_connect_needs_keys_first():
    with pytest.raises(AppError) as error:
        await BrokerSession().connect(FakeClient({}), "x")
    assert error.value.status == 428


@pytest.mark.parametrize("pasted", ["", "   ", "http://127.0.0.1/?state=1"])
async def test_connect_without_a_token_in_the_paste(pasted):
    with pytest.raises(AppError) as error:
        await armed().connect(FakeClient({}), pasted)
    assert error.value.status == 400 and "No request token" in error.value.message


async def test_a_response_with_no_token_lists_field_names_only_never_values():
    session = armed()
    with pytest.raises(AppError) as error:
        await session.connect(FakeClient({"message": "Invalid request token", "secretThing": "SHOULD-NOT-APPEAR"}),
                              redirect())
    assert "Invalid request token" in error.value.message and "secretThing" in error.value.message
    assert "SHOULD-NOT-APPEAR" not in error.value.message and session.access_token is None


async def test_a_failed_reconnect_leaves_the_working_session_alone():
    clock = Clock()
    session = armed(clock)
    session.restore(api_key=None, secret_key=None, access_token="GOOD", issued_at=clock())
    with pytest.raises(AppError):
        await session.connect(FakeClient({"message": "nope"}), redirect())
    assert session.access_token == "GOOD"


# ------------------------------------------------------- response extraction

def test_access_token_is_found_in_every_plausible_place():
    assert extract_access_token({"accessToken": "A"}) == "A"
    assert extract_access_token({"access_token": "B"}) == "B"
    assert extract_access_token({"data": {"token": "C"}}) == "C"
    assert extract_access_token({"data": {"accessToken": "D"}}) == "D"
    assert extract_access_token({"data": "str", "token": "not-top-level"}) is None
    assert extract_access_token({"accessToken": "  "}) is None


def test_customer_id_is_found_by_key_name_and_must_be_numeric():
    assert extract_customer_id({"customerId": 123}) == "123"
    assert extract_customer_id({"data": {"customer_id": "456"}}) == "456"
    assert extract_customer_id({"data": {"CustId": " 789 "}}) == "789"
    assert extract_customer_id({"customerName": "Asha", "data": {"cust": "N/A"}}) is None
    assert extract_customer_id({"data": "x"}) is None
