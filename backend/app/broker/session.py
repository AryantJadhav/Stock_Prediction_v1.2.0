"""One Sharekhan broker session: keys, the daily access token, and its expiry.

Sharekhan access tokens die at midnight India time, not after a fixed lifetime,
so "is it still good" is a question about the IST calendar day. A token issued
yesterday is already dead even though it is still held in memory; reporting that
plainly beats letting every downstream call fail with an opaque auth error.

The process holds one session per slot (primary, and an optional secondary used
only to split live-feed subscription load). Credentials are stored per user in
Supabase, but the running app talks to the broker as one account at a time -- the
same model as the old backend.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from ..errors import AppError
from .client import Credentials, SharekhanClient
from .handshake import build_session_token, extract_request_token

# Fixed offset: India has no daylight saving, and this avoids depending on a
# time-zone database that Windows does not ship.
IST = timezone(timedelta(hours=5, minutes=30), "IST")


def _now() -> datetime:
    return datetime.now(IST)


def parse_issued_at(value: str | None) -> datetime | None:
    """A stored ISO timestamp -> aware datetime, or None when unreadable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _first_text(node: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def extract_access_token(response: dict[str, Any]) -> str | None:
    """The response shape is not documented, so look in the plausible places."""
    found = _first_text(response, "accessToken", "access_token")
    data = response.get("data")
    if not found and isinstance(data, dict):
        found = _first_text(data, "accessToken", "access_token", "token")
    return found


def extract_customer_id(response: dict[str, Any]) -> str | None:
    """Search by key name, not position: the field's spelling and nesting are
    undocumented (customerId / customer_id / cust_id, top level or in `data`)."""
    for node in (response, response.get("data")):
        if not isinstance(node, dict):
            continue
        for key, value in node.items():
            if "cust" not in key.lower():
                continue
            text = str(value).strip()
            if text.isdigit():
                return text
    return None


class BrokerSession:
    def __init__(self, name: str = "primary", *, vendor_key: str = "", version_id: str = "",
                 state: int = 12345, customer_id: str = "", clock: Callable[[], datetime] = _now):
        self.name = name
        self.vendor_key = vendor_key.strip() or None
        self.version_id = version_id.strip() or None
        self.state = state
        self._clock = clock
        self.api_key: str | None = None
        self.secret_key: str | None = None
        self.access_token: str | None = None
        self.issued_at: datetime | None = None
        # A configured id is only a fallback: a real login response overwrites it,
        # so a stale configured value can never mask the account actually signed in.
        self.customer_id: str | None = customer_id.strip() or None

    # ---------------------------------------------------------------- setters

    def configure(self, api_key: str, secret_key: str | None = None) -> None:
        """Set the API key, and the secret only when one is supplied.

        A blank secret means "keep what is held", not "clear it": the connection
        page never shows the stored secret, so a returning user re-saving the API
        key submits an empty secret field.
        """
        self.api_key = api_key.strip()
        if secret_key and secret_key.strip():
            self.secret_key = secret_key.strip()

    def restore(self, *, api_key: str | None, secret_key: str | None,
                access_token: str | None, issued_at: datetime | None) -> None:
        """Reinstate saved keys and, if given, a previously issued token, so a
        backend restart does not force a fresh login.

        `issued_at` is carried across so status() can still tell whether the token
        crossed midnight -- a stale token must not look fresh because it was
        loaded a moment ago.
        """
        if api_key and api_key.strip():
            self.api_key = api_key.strip()
        if secret_key and secret_key.strip():
            self.secret_key = secret_key.strip()
        if access_token and access_token.strip():
            self.access_token = access_token.strip()
            self.issued_at = issued_at or self._clock()

    def set_customer_id(self, value: str | None) -> None:
        self.customer_id = value.strip() if value and value.strip() else None

    def clear_token(self) -> None:
        self.access_token = None
        self.issued_at = None

    # ------------------------------------------------------------------ state

    def _today(self) -> date:
        return self._clock().astimezone(IST).date()

    def token_is_from_today(self, issued_at: datetime | None) -> bool:
        return issued_at is not None and issued_at.astimezone(IST).date() >= self._today()

    @property
    def usable(self) -> bool:
        """A token is held and was issued today (IST)."""
        return bool(self.access_token) and self.token_is_from_today(self.issued_at)

    def credentials(self) -> Credentials | None:
        if not self.api_key:
            return None
        return Credentials(self.api_key, self.access_token if self.usable else None, self.vendor_key)

    def status(self) -> dict[str, Any]:
        if not self.access_token or self.issued_at is None:
            return {"present": False, "issuedAt": None, "expiredLikely": False, "minutesRemaining": 0,
                    "detail": "Not connected. Generate a token and paste the redirect URL to connect."}
        now = self._clock().astimezone(IST)
        issued_day = self.issued_at.astimezone(IST).date()
        if issued_day < now.date():
            return {"present": True, "issuedAt": self.issued_at.isoformat(), "expiredLikely": True,
                    "minutesRemaining": 0,
                    "detail": f"Token was issued on {issued_day} IST and expired at 11:59 PM that day. "
                              "Generate a new one."}
        # The token dies at the IST day boundary, so "time left" is the distance
        # to the next midnight rather than a fixed lifetime.
        midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tzinfo=IST)
        minutes = int((midnight - now).total_seconds() // 60)
        return {"present": True, "issuedAt": self.issued_at.isoformat(), "expiredLikely": False,
                "minutesRemaining": minutes,
                "detail": f"Active until 11:59 PM IST today — about {minutes // 60}h {minutes % 60}m left."}

    # ------------------------------------------------------------------ login

    def login_url(self) -> str:
        if not self.api_key:
            raise AppError(428, "Save the API key first.", code="broker_not_configured")
        return SharekhanClient.login_url(self.api_key, self.vendor_key, self.version_id, self.state)

    async def connect(self, client: SharekhanClient, raw_request_token: str) -> None:
        """Exchange the pasted request token (or whole redirect URL) for an
        access token and hold it. Raises AppError with the reason on failure."""
        if not self.api_key or not self.secret_key:
            raise AppError(428, "Save the API key and secret key first.", code="broker_not_configured")
        token = extract_request_token(raw_request_token)
        if not token:
            raise AppError(400, "No request token found. Paste the whole redirect URL, or just the "
                                "RequestToken value from it.")
        # Which alphabet to send depends on whether a version id is configured;
        # the two are not interchangeable (see handshake.py).
        session_token = build_session_token(token, self.secret_key, versioned=self.version_id is not None)
        response = await client.access_token(api_key=self.api_key, session_token=session_token,
                                             state=self.state, vendor_key=self.vendor_key,
                                             version_id=self.version_id)
        issued = extract_access_token(response)
        if not issued:
            # Field NAMES only -- the response may contain the token itself.
            raise AppError(502, "Sharekhan answered but no access token was found in the response "
                                f"(fields: {sorted(response.keys())}). It may have rejected the "
                                f"request token: {response.get('message', 'no message')}")
        self.access_token = issued
        self.issued_at = self._clock()
        # Holdings, positions and funds all need the customer id and it cannot be
        # derived from the token, so capture it from the only response carrying it.
        found = extract_customer_id(response)
        if found:
            self.customer_id = found
