"""Sharekhan REST client (async, httpx).

Written against the vendor's published Python SDK (Sharekhan-API/shareconnectpython)
rather than depending on it: that package is unmaintained since 2024, is
synchronous, pins long-dead crypto packages, prints request data to stdout, and
its README constructs the client in a way that silently drops the access token.

Behaviour observed against the live API rather than assumed:
  * /master/{exchange} needs NO authentication. The instrument list is public.
  * Private endpoints answer a missing or expired token with a 302 redirect
    (to the login page), not a 401. The vendor SDK follows the redirect and then
    fails with an opaque "could not parse JSON"; here a redirect is reported as
    what it means -- the access token was rejected.
  * TLS verifies normally, so no certificate checks are disabled.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from ..errors import AppError

BASE_URL = "https://api.sharekhan.com"
LOGIN_URL = f"{BASE_URL}/skapi/auth/login.html"

MASTER_TIMEOUT_S = 90     # NSE F&O alone is ~74,000 instruments (tens of MB)
DEFAULT_TIMEOUT_S = 30

TOKEN_REJECTED = "broker_token_rejected"


@dataclass(frozen=True)
class Credentials:
    api_key: str
    access_token: str | None = None
    vendor_key: str | None = None


def _seg(value: Any) -> str:
    """One URL path segment: quoted, so an exchange or symbol can never add a '/'."""
    return quote(str(value), safe="")


class SharekhanClient:
    def __init__(self, http: httpx.AsyncClient, base_url: str = BASE_URL):
        self._http = http
        self._base = base_url.rstrip("/")

    # ------------------------------------------------------------------ login

    @staticmethod
    def login_url(api_key: str, vendor_key: str | None, version_id: str | None, state: int) -> str:
        """Where to send the user to sign in to Sharekhan."""
        url = f"{LOGIN_URL}?api_key={quote(api_key, safe='')}"
        if vendor_key:
            url += f"&vendor_key={quote(vendor_key, safe='')}"
        url += f"&state={state}"
        if version_id:
            url += f"&version_id={quote(version_id, safe='')}"
        return url

    async def access_token(self, *, api_key: str, session_token: str, state: int,
                           vendor_key: str | None, version_id: str | None) -> dict[str, Any]:
        """Exchange the re-encrypted request token for an access token."""
        body: dict[str, Any] = {"apiKey": api_key, "requestToken": session_token, "state": state}
        if vendor_key:
            body["vendorkey"] = vendor_key
        if version_id:
            body["versionId"] = version_id
        headers = self._headers(Credentials(api_key, None, vendor_key))
        result = await self._request("POST", "/skapi/services/access/token", headers=headers,
                                     content=json.dumps(body), timeout=DEFAULT_TIMEOUT_S)
        if not isinstance(result, dict):
            raise AppError(502, "Sharekhan returned an empty response to the token request.")
        return result

    # ------------------------------------------------------------- market data

    async def master(self, exchange: str) -> dict[str, Any]:
        """Instrument master for one exchange code (NC, BC, RN, NF, MX). Public."""
        result = await self._request("GET", f"/skapi/services/master/{_seg(exchange)}",
                                     headers={"Content-type": "application/json"},
                                     timeout=MASTER_TIMEOUT_S)
        if not isinstance(result, dict):
            raise AppError(502, f"Sharekhan returned an empty instrument master for {exchange}.")
        return result

    async def historical(self, exchange: str, scrip_code: Any, interval: str,
                         creds: Credentials) -> dict[str, Any] | None:
        """Historical bars. None when Sharekhan returns an empty body, which it
        does for an instrument with nothing to report (a thin currency contract
        with no trades in the window)."""
        return await self._private_get(
            f"/skapi/services/historical/{_seg(exchange)}/{_seg(scrip_code)}/{_seg(interval)}", creds)

    # --------------------------------------------------------------- portfolio

    async def holdings(self, customer_id: Any, creds: Credentials) -> dict[str, Any] | None:
        return await self._private_get(f"/skapi/services/holdings/{_seg(customer_id)}", creds)

    async def positions(self, customer_id: Any, creds: Credentials) -> dict[str, Any] | None:
        """Positions. The SDK exposes this as `trades` and its README labels it
        "Retrieves all positions"."""
        return await self._private_get(f"/skapi/services/trades/{_seg(customer_id)}", creds)

    async def funds(self, exchange: str, customer_id: Any, creds: Credentials) -> dict[str, Any] | None:
        return await self._private_get(
            f"/skapi/services/limitstmt/{_seg(exchange)}/{_seg(customer_id)}", creds)

    # ---------------------------------------------------------------- plumbing

    @staticmethod
    def _headers(creds: Credentials) -> dict[str, str]:
        headers = {"api-key": creds.api_key, "Content-type": "application/json"}
        if creds.access_token:
            headers["access-token"] = creds.access_token
            headers["Authorization"] = creds.access_token   # raw token, no "Bearer", as the SDK sends it
        if creds.vendor_key:
            headers["vendor-key"] = creds.vendor_key
        return headers

    async def _private_get(self, path: str, creds: Credentials) -> dict[str, Any] | None:
        if not creds.access_token:
            raise AppError(428, "No Sharekhan access token. Connect the broker session first.",
                           code="broker_not_connected")
        return await self._request("GET", path, headers=self._headers(creds), timeout=DEFAULT_TIMEOUT_S,
                                   empty_ok=True)

    async def _request(self, method: str, path: str, *, headers: dict[str, str], timeout: float,
                       content: str | None = None, empty_ok: bool = False) -> Any:
        try:
            # follow_redirects stays False: a redirect IS the "token rejected" signal.
            response = await self._http.request(method, self._base + path, headers=headers,
                                                content=content, timeout=timeout)
        except httpx.HTTPError as error:
            # type(error).__name__ only: str(error) can echo the request URL.
            raise AppError(502, f"Could not reach Sharekhan ({type(error).__name__}). "
                                "Check the internet connection and try again.") from None

        if response.status_code in (301, 302, 303, 307, 308, 401, 403):
            raise AppError(502, "Sharekhan rejected the request (the access token is missing, expired or "
                                f"invalid; HTTP {response.status_code}). Reconnect the broker session.",
                           code=TOKEN_REJECTED)
        if not response.content.strip():
            if empty_ok:
                return None
            raise AppError(502, f"Sharekhan returned an empty response (HTTP {response.status_code}).")
        try:
            data = response.json()
        except ValueError:
            snippet = response.text.strip()[:120].replace("\n", " ")
            raise AppError(502, f"Sharekhan returned a non-JSON response (HTTP {response.status_code}): "
                                f"{snippet}") from None
        if response.status_code >= 400 or (isinstance(data, dict) and data.get("error_type")):
            detail = data.get("message") if isinstance(data, dict) else None
            raise AppError(502, f"Sharekhan error (HTTP {response.status_code}): {detail or 'no detail given'}")
        return data
