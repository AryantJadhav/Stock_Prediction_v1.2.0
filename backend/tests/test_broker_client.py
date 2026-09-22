"""SharekhanClient against a mock transport. Nothing here touches the network."""
import json

import httpx
import pytest

from app.broker.client import BASE_URL, Credentials, SharekhanClient, TOKEN_REJECTED
from app.errors import AppError

CREDS = Credentials("KEY", "TOKEN", None)


def make(handler) -> tuple[SharekhanClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return SharekhanClient(httpx.AsyncClient(transport=httpx.MockTransport(record))), seen


def ok(body=None, status=200):
    return lambda request: httpx.Response(status, json=body if body is not None else {"status": 200, "data": []})


# ---------------------------------------------------------------- login URL

def test_login_url_includes_only_what_was_given():
    assert SharekhanClient.login_url("K", None, None, 12345) == \
        "https://api.sharekhan.com/skapi/auth/login.html?api_key=K&state=12345"
    assert SharekhanClient.login_url("K", "V", "1005", 9) == \
        "https://api.sharekhan.com/skapi/auth/login.html?api_key=K&vendor_key=V&state=9&version_id=1005"


def test_login_url_escapes_values():
    assert "api_key=a%26b%3Dc" in SharekhanClient.login_url("a&b=c", "", "", 1)


# ------------------------------------------------------------- access token

async def test_access_token_request_shape():
    client, seen = make(ok({"data": {"token": "T"}}))
    out = await client.access_token(api_key="K", session_token="S", state=12345, vendor_key="V", version_id="1005")
    request = seen[0]
    assert (request.method, str(request.url)) == ("POST", f"{BASE_URL}/skapi/services/access/token")
    assert json.loads(request.content) == {"apiKey": "K", "requestToken": "S", "state": 12345,
                                           "vendorkey": "V", "versionId": "1005"}
    assert request.headers["api-key"] == "K" and request.headers["vendor-key"] == "V"
    assert "access-token" not in request.headers          # there is no token yet
    assert out == {"data": {"token": "T"}}


async def test_optional_fields_are_omitted_not_sent_empty():
    client, seen = make(ok({"ok": 1}))
    await client.access_token(api_key="K", session_token="S", state=1, vendor_key=None, version_id=None)
    assert json.loads(seen[0].content) == {"apiKey": "K", "requestToken": "S", "state": 1}
    assert "vendor-key" not in seen[0].headers


# --------------------------------------------------------------------- master

async def test_master_is_public_and_sends_no_credentials():
    client, seen = make(ok({"status": 200, "message": "master", "data": [{"scripCode": 1}]}))
    out = await client.master("NC")
    assert out["data"] == [{"scripCode": 1}]
    assert str(seen[0].url) == f"{BASE_URL}/skapi/services/master/NC"
    assert not {"api-key", "access-token", "authorization"} & set(seen[0].headers)


async def test_path_segments_cannot_escape():
    client, seen = make(ok())
    await client.master("NC/../x")
    await client.historical("N C", "1/2", "1 minute", CREDS)
    assert "/master/NC%2F..%2Fx" in str(seen[0].url)
    assert str(seen[1].url).endswith("/historical/N%20C/1%2F2/1%20minute")


# ------------------------------------------------------------- private routes

@pytest.mark.parametrize("call,path", [
    (lambda c: c.holdings(123, CREDS), "/skapi/services/holdings/123"),
    (lambda c: c.positions(123, CREDS), "/skapi/services/trades/123"),
    (lambda c: c.funds("NC", 123, CREDS), "/skapi/services/limitstmt/NC/123"),
    (lambda c: c.historical("NC", 2885, "daily", CREDS), "/skapi/services/historical/NC/2885/daily"),
])
async def test_private_routes_and_headers(call, path):
    client, seen = make(ok())
    await call(client)
    request = seen[0]
    assert request.method == "GET" and request.url.path == path
    # Both headers, and the raw token -- no "Bearer" -- exactly as the vendor SDK sends them.
    assert request.headers["access-token"] == "TOKEN" and request.headers["authorization"] == "TOKEN"
    assert request.headers["api-key"] == "KEY" and request.headers["content-type"] == "application/json"


async def test_vendor_key_header_only_when_configured():
    client, seen = make(ok())
    await client.holdings(1, Credentials("K", "T", "VENDOR"))
    assert seen[0].headers["vendor-key"] == "VENDOR"


async def test_private_calls_without_a_token_fail_before_touching_the_network():
    client, seen = make(ok())
    with pytest.raises(AppError) as error:
        await client.holdings(1, Credentials("K", None))
    assert error.value.status == 428 and error.value.code == "broker_not_connected" and not seen


# ---------------------------------------------------------------- failure modes

@pytest.mark.parametrize("status", [301, 302, 307, 401, 403])
async def test_a_redirect_or_401_means_the_token_was_rejected(status):
    """Observed live: Sharekhan answers a bad token on a private route with 302."""
    client, seen = make(lambda r: httpx.Response(status, headers={"location": "https://x/login"}))
    with pytest.raises(AppError) as error:
        await client.holdings(1, CREDS)
    assert error.value.code == TOKEN_REJECTED and error.value.status == 502
    assert f"HTTP {status}" in error.value.message and len(seen) == 1   # and the redirect was NOT followed


async def test_empty_body_is_none_for_private_routes_but_an_error_for_the_master():
    client, _ = make(lambda r: httpx.Response(200, content=b""))
    assert await client.historical("RN", 1, "1minute", CREDS) is None
    assert await client.holdings(1, CREDS) is None
    with pytest.raises(AppError) as error:
        await client.master("NC")
    assert "empty" in error.value.message


async def test_non_json_body_is_reported_with_a_snippet():
    client, _ = make(lambda r: httpx.Response(200, text="<html>\nMaintenance window\n</html>"))
    with pytest.raises(AppError) as error:
        await client.holdings(1, CREDS)
    assert "non-JSON" in error.value.message and "Maintenance window" in error.value.message


async def test_api_errors_carry_sharekhans_message():
    client, _ = make(lambda r: httpx.Response(400, json={"error_type": "InputException", "message": "Invalid Chart Period"}))
    with pytest.raises(AppError) as error:
        await client.historical("NC", 1, "bogus", CREDS)
    assert "Invalid Chart Period" in error.value.message
    client, _ = make(lambda r: httpx.Response(200, json={"error_type": "TokenException", "message": "bad"}))
    with pytest.raises(AppError):
        await client.holdings(1, CREDS)


async def test_network_failures_are_502_and_never_echo_the_url_or_token():
    def boom(request):
        raise httpx.ConnectError(f"cannot connect to {request.url} with {request.headers['access-token']}")
    client, _ = make(boom)
    with pytest.raises(AppError) as error:
        await client.holdings(1, CREDS)
    assert error.value.status == 502 and "ConnectError" in error.value.message
    assert "TOKEN" not in error.value.message and "sharekhan.com" not in error.value.message


async def test_a_non_object_token_response_is_an_error():
    client, _ = make(ok([1, 2, 3]))
    with pytest.raises(AppError):
        await client.access_token(api_key="K", session_token="S", state=1, vendor_key=None, version_id=None)
