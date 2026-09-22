"""Holdings and positions from the broker, the symbol universe, and public config.

Holdings and positions need the Sharekhan customer id: it is captured from the
login response, can be set by hand, or is restored from the saved account. When
it is unknown the reply says exactly what to do (428) instead of a bare failure.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request

from ..auth.deps import current_user
from ..db import DatabaseUnavailable
from ..errors import AppError

router = APIRouter(tags=["portfolio"])


def array_in(node: Any) -> list[dict[str, Any]] | None:
    """First array of objects anywhere in the payload: the row shape is undocumented,
    so look for the list instead of assuming its key."""
    if isinstance(node, dict):
        for value in node.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
        for value in node.values():
            found = array_in(value)
            if found is not None:
                return found
    return None


async def _fetch(request: Request, kind: str) -> dict[str, Any]:
    state = request.app.state
    session = state.broker
    if session.api_key is None:
        raise AppError(428, "Save the Sharekhan API key and connect the broker session first.",
                       code="broker_not_configured")
    customer = session.customer_id
    if not customer:
        raise AppError(428, "No customer id is available. It is captured from the Sharekhan login response, so "
                            "reconnect the broker session; if your account's response omits it, enter it on the "
                            "broker connection page.", code="customer_id_missing")
    creds = session.credentials()
    call = state.sharekhan.holdings if kind == "holdings" else state.sharekhan.positions
    payload = await call(customer, creds)
    if payload is None:
        # An empty body is how Sharekhan reports "nothing to show" for an account with no rows.
        return {"rows": [], "customerId": customer,
                "note": "The broker returned an empty response, which usually means nothing to show."}
    rows = array_in(payload) or []
    return {"rows": rows, "customerId": customer, "apiMessage": str(payload.get("message", ""))}


@router.get("/api/portfolio/holdings")
async def holdings(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    return await _fetch(request, "holdings")


@router.get("/api/portfolio/positions")
async def positions(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    return await _fetch(request, "positions")


@router.get("/api/companies")
async def companies(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    """The tradable universe, from the same table the ingestion writes to, so the
    two cannot disagree: add a company and it appears with no UI change."""
    try:
        rows = await asyncio.to_thread(
            request.app.state.db.query,
            "SELECT symbol, company_name, sector, industry FROM company ORDER BY symbol")
    except DatabaseUnavailable as error:
        raise AppError(503, f"Could not read the company table: {error}", code="database_unavailable") from error
    items = [{"symbol": r["symbol"], "name": r["company_name"] or None,
              "sector": r["sector"] or None, "industry": r["industry"] or None} for r in rows]
    return {"count": len(items), "companies": items}


@router.get("/api/config")
async def config(request: Request) -> dict[str, Any]:
    """What the page needs before anyone has signed in. The Clerk publishable key is
    public by design; serving it from here keeps it, and the issuer the backend
    verifies against, configured in one place."""
    settings = request.app.state.settings
    return {"clerkPublishableKey": settings.clerk_publishable_key, "app": "StockPulse"}
