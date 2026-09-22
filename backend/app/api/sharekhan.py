"""Sharekhan broker session endpoints.

Every endpoint needs an app session. (The old backend left most of these open:
anyone who could reach the port could read the instrument list or change the API
key of a running session.)

Two slots share one implementation: the primary session, and an optional
secondary one used only to split live-feed subscription slots.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from ..auth.deps import current_user
from ..broker.session import IST, BrokerSession, parse_issued_at
from ..errors import AppError

log = logging.getLogger(__name__)


class _Body(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


class Configure(_Body):
    api_key: str = Field(alias="apiKey")
    secret_key: str | None = Field(default=None, alias="secretKey")


class Connect(_Body):
    request_token: str = Field(alias="requestToken")


class CustomerId(_Body):
    customer_id: str = Field(alias="customerId")


class ScripCodes(_Body):
    symbols: list[str]
    exchange: str = "NC"


@dataclass(frozen=True)
class Slot:
    """What differs between the primary and secondary session."""
    secondary: bool

    def session(self, request: Request) -> BrokerSession:
        return request.app.state.broker2 if self.secondary else request.app.state.broker

    async def load(self, request: Request, user: str):
        store = request.app.state.credentials
        return await (store.load_secondary(user) if self.secondary else store.load(user))

    async def save_token(self, request: Request, user: str, token: str) -> None:
        store = request.app.state.credentials
        await (store.save_secondary_access_token(user, token) if self.secondary
               else store.save_access_token(user, token))


def _status(session: BrokerSession) -> dict[str, Any]:
    return {**session.status(), "configured": session.api_key is not None,
            "hasSecret": session.secret_key is not None, "customerId": session.customer_id}


def _register(router: APIRouter, slot: Slot) -> None:
    @router.post("/configure")
    async def configure(body: Configure, request: Request, user: str = Depends(current_user)):
        """Hold the API key (and secret, when supplied) for this run. Saving them to
        the account is /api/broker/credentials; this only arms the login flow."""
        if not body.api_key.strip():
            raise AppError(400, "apiKey is required")
        slot.session(request).configure(body.api_key, body.secret_key)
        return {"configured": True}

    @router.get("/login-url")
    async def login_url(request: Request, user: str = Depends(current_user)):
        return {"url": slot.session(request).login_url()}

    @router.post("/connect")
    async def connect(body: Connect, request: Request, user: str = Depends(current_user)):
        session, state = slot.session(request), request.app.state
        await session.connect(state.sharekhan, body.request_token)
        state.feed.session_changed()
        # Persist the token so it outlives this process. Best effort on purpose: a
        # Supabase outage must not turn a successful Sharekhan login into a
        # reported failure -- the session is live either way.
        saved = False
        try:
            await slot.save_token(request, user, session.access_token or "")
            saved = True
        except Exception as error:  # noqa: BLE001
            log.warning("Could not persist the %s access token: %s", session.name, error)
        return {"connected": True, "tokenSaved": saved}

    @router.post("/restore")
    async def restore(request: Request, user: str = Depends(current_user)):
        """Reload this user's saved keys and today's access token, so a backend
        restart does not cost a fresh Sharekhan login."""
        session, state = slot.session(request), request.app.state
        saved = await slot.load(request, user)
        if saved is None or not saved.api_key:
            raise AppError(404, "No saved Sharekhan credentials for this account.")
        issued = parse_issued_at(saved.token_issued_at)
        # A token issued on an earlier IST day is already dead. Restoring it would
        # report a healthy session that fails on the first real call -- worse than
        # "not connected", because it hides the reason. The KEYS still restore, so
        # the login flow works without retyping them.
        token_ok = bool(saved.access_token) and session.token_is_from_today(issued)
        session.restore(api_key=saved.api_key, secret_key=saved.secret_key,
                        access_token=saved.access_token if token_ok else None, issued_at=issued)
        if not slot.secondary and saved.customer_id and saved.customer_id.strip():
            session.set_customer_id(saved.customer_id)
        state.feed.session_changed()
        result = _status(session)
        if saved.access_token and not token_ok:
            when = issued.astimezone(IST).date() if issued else "an earlier day"
            result["detail"] = (f"The saved access token was issued on {when} and expired at midnight IST. "
                                "Generate a new one.")
        return {"restored": {"keys": True, "token": token_ok}, "session": result}

    @router.get("/status" if slot.secondary else "/session")
    async def session_status(request: Request, user: str = Depends(current_user)):
        return _status(slot.session(request))


def build_routers() -> tuple[APIRouter, APIRouter]:
    primary = APIRouter(prefix="/api/sharekhan", tags=["sharekhan"])
    secondary = APIRouter(prefix="/api/sharekhan/secondary", tags=["sharekhan"])
    _register(primary, Slot(secondary=False))
    _register(secondary, Slot(secondary=True))

    @primary.post("/customer-id")
    async def set_customer_id(body: CustomerId, request: Request, user: str = Depends(current_user)):
        """Set the customer id by hand, for accounts whose login response omits it.
        Saving it to the account is /api/broker/customer-id."""
        if not body.customer_id.strip():
            raise AppError(400, "customerId is required")
        request.app.state.broker.set_customer_id(body.customer_id)
        return {"customerId": request.app.state.broker.customer_id}

    @primary.get("/instruments")
    async def instruments(request: Request, exchange: str = "NC", refresh: bool = False,
                          user: str = Depends(current_user)):
        """Instrument master for an exchange as symbol -> scripCode. Cached."""
        return await request.app.state.instruments.symbols(exchange, refresh)

    @primary.get("/scrip-codes")
    async def scrip_codes_get(request: Request, symbols: str = Query(...), exchange: str = "NC",
                              user: str = Depends(current_user)):
        wanted = [s.strip() for s in symbols.split(",") if s.strip()]
        if not wanted:
            raise AppError(400, "symbols must not be empty")
        return (await request.app.state.instruments.resolve(exchange, wanted)).as_dict()

    @primary.post("/scrip-codes")
    async def scrip_codes_post(body: ScripCodes, request: Request, user: str = Depends(current_user)):
        """Same as the GET form with the list in a body: ~529 symbols in a query
        string overflow the server's header limit and fail as an opaque 400."""
        if not body.symbols:
            raise AppError(400, "symbols must not be empty")
        return (await request.app.state.instruments.resolve(body.exchange or "NC", body.symbols)).as_dict()

    return primary, secondary
