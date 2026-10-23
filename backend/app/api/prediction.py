"""The prediction panel's data source.

No model is designated production-ready yet (see the repo's per-branch status
docs), so this is plumbing: an authenticated proxy to whatever service
`PREDICTION_SERVICE_URL` names, shaped exactly like the rest of the API
(`{"message", "status", "code"?}` errors, the model's own wording passed
through). Point the setting at a real service and the panel goes live with no
other change here.
"""
from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from ..auth.deps import current_user
from ..errors import AppError
from ..market.timeframes import is_timeframe

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

_SYMBOL = re.compile(r"^[A-Za-z0-9&._-]{1,32}$")
# The decision layer's time periods (assembler/decision): intraday for the next 5, 15 or 45 minutes
# ("intraday" alone = 15 minutes, kept for older clients), 1-2 weeks, 1-6 months.
PERIODS = ("intraday_5m", "intraday_15m", "intraday_45m", "intraday", "short", "long")


@router.get("/status")
async def status(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    client = request.app.state.prediction
    result = await client.health()
    return {"serviceUrl": client.base_url, **result}


@router.get("/symbols")
async def symbols(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    """The stocks the decision layer covers: the app's watchlist shows these. `symbols` is null when
    the prediction service cannot say, and the app then falls back to the whole universe."""
    return {"symbols": await request.app.state.prediction.symbols()}


@router.get("/pnl")
async def pnl(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    """The live Rs 1 lakh paper account following the 5-minute intraday decisions; the Live P&L page."""
    return await request.app.state.prediction.pnl()


@router.get("")
async def predict(request: Request, symbol: str = Query(...), timeframe: str = Query("15m"),
                  period: str = Query("short"), asOf: str | None = Query(None, alias="asOf"),
                  user: str = Depends(current_user)) -> dict[str, Any]:
    clean_symbol = symbol.strip().upper()
    if not _SYMBOL.match(clean_symbol):
        raise AppError(400, "Not a valid symbol.")
    if not is_timeframe(timeframe):
        raise AppError(400, "timeframe must be one of the chart's timeframes (1m, 3m, 5m, 15m, 30m, 45m, 1h, 1d).")
    if period not in PERIODS:
        raise AppError(400, f"period must be one of: {', '.join(PERIODS)}.")
    return await request.app.state.prediction.predict(clean_symbol, timeframe, asOf, period)
