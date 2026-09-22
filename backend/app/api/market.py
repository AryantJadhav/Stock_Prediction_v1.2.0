"""Market endpoints: the live WebSocket, stored+live candle history, market state.

/ws/market is the screen's live connection (protocol in market/hub.py). The REST
candle endpoint serves the same merged history for anything that is not a live
screen -- and replaces the old /api/history, which returned a random walk for
four hard-coded symbols.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect

from ..auth.deps import current_user
from ..broker.feedkeys import clean_exchange, clean_symbol
from ..errors import AppError
from ..market.hub import CANDLE_EXCHANGES, MAX_HISTORY
from ..market.timeframes import TIMEFRAMES, is_timeframe

router = APIRouter(tags=["market"])


class StarletteTransport:
    """Adapts a Starlette WebSocket to the hub's transport interface."""

    def __init__(self, websocket: WebSocket):
        self._ws = websocket

    async def send(self, text: str) -> None:
        await self._ws.send_text(text)

    async def receive(self) -> str | None:
        try:
            return await self._ws.receive_text()
        except WebSocketDisconnect:
            return None
        except RuntimeError:          # already closed
            return None

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self._ws.close(code=code, reason=reason)


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """A browser page may only open this socket from the app's own origin.

    Without the check any web page the user happens to visit could open
    ws://localhost:8081 in their browser. It still could not authenticate (the
    session token lives in this origin's sessionStorage), but there is no reason
    to let it get that far. Non-browser clients send no Origin and are allowed.
    """
    if not origin:
        return True
    return bool(host) and urlparse(origin).netloc.lower() == host.lower()


@router.websocket("/ws/market")
async def market_socket(websocket: WebSocket) -> None:
    if not origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host")):
        await websocket.close(code=4403)
        return
    await websocket.accept()
    await websocket.app.state.hub.serve(StarletteTransport(websocket))


@router.get("/api/candles/{symbol}")
async def candles(symbol: str, request: Request, exchange: str = "NC", timeframe: str = "1m",
                  limit: int = Query(300, ge=1, le=MAX_HISTORY), user: str = Depends(current_user)) -> dict[str, Any]:
    """Stored history merged with today's live candles, oldest first."""
    clean, ex = clean_symbol(symbol), clean_exchange(exchange)
    if clean is None or ex is None:
        raise AppError(400, "A valid symbol and two-letter exchange code are required.")
    if not is_timeframe(timeframe):
        raise AppError(400, f"Unknown timeframe {timeframe!r}. Use one of: {', '.join(TIMEFRAMES)}.")
    if ex not in CANDLE_EXCHANGES:
        raise AppError(400, f"Candles are available for {' and '.join(CANDLE_EXCHANGES)}, not {ex}.")
    state = request.app.state
    # No feed key (master unreachable, unknown to the broker) still allows the
    # stored history; only the live part is lost.
    key = await state.resolver.key_for(clean, ex) or ""
    found = await state.candle_service.candles(clean, key, timeframe, limit)
    return {"symbol": clean, "exchange": ex, "timeframe": timeframe, "candles": [c.as_dict() for c in found.candles],
            "sources": found.sources, "note": found.note,
            "chartTime": "India wall-clock time encoded as UTC, so the chart axis reads 09:15 not 03:45"}


@router.get("/api/market/status")
async def market_status(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    state = request.app.state
    return {"clock": state.clock.describe(), "hub": state.hub.stats(), "feed": state.feed.status()}
