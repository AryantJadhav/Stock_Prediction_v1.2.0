"""Live prices for the instruments currently on screen.

The browser sends the symbols it is displaying; this resolves them to feed keys,
keeps the broker subscription aligned with that set (as one lease among several,
see broker/feed.py) and returns the latest ticks. Nothing is persisted.

A symbol with no live tick (market closed, or nothing traded yet) is filled from its last
STORED bar and labelled `source: "close"`, so a screen never mistakes a stale price for a live
one and never shows 0 for "no data" (a missing price stays missing).
"""
from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from ..auth.deps import current_user

router = APIRouter(prefix="/api/live", tags=["live"])

MAX_SYMBOLS = 1000
# Every filled symbol is one query (the price tables are per symbol), so a 1000-symbol watch outside market
# hours must not become 1000 queries in one request. The screens send the visible rows (a few dozen).
MAX_FILLS = 60
_EXCHANGE = re.compile(r"^[A-Z]{2}$")


class WatchRequest(BaseModel):
    symbols: list[str] = Field(default_factory=list, max_length=MAX_SYMBOLS)
    exchanges: list[str] = Field(default_factory=list, max_length=5)


@router.post("/watch")
async def watch(body: WatchRequest, request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    """Set the watched instruments and return their current prices.

    One call rather than separate subscribe and read endpoints: the screen always
    wants both, and splitting them leaves a window where it has subscribed but has
    nothing to show.
    """
    feed = request.app.state.feed
    exchanges = [e.strip().upper() for e in body.exchanges if _EXCHANGE.match(e.strip().upper())] or ["NC"]

    keys_by_symbol: dict[str, dict[str, str]] = {}
    all_keys: list[str] = []
    for raw in body.symbols:
        symbol = (raw or "").strip().upper()
        if not symbol:
            continue
        per_exchange: dict[str, str] = {}
        for exchange in exchanges:
            key = await request.app.state.resolver.key_for(symbol, exchange)
            if key:
                per_exchange[exchange] = key
                all_keys.append(key)
        if per_exchange:
            keys_by_symbol[symbol] = per_exchange

    feed.watch("quotes", all_keys)
    ticks = feed.snapshot(all_keys)

    # Prices keyed by SYMBOL with one entry per exchange, so the UI does not need
    # to know anything about feed-key construction.
    prices: dict[str, dict[str, Any]] = {}
    history = request.app.state.history
    fills = 0
    for symbol, per_exchange in keys_by_symbol.items():
        by_segment = {ex: {**ticks[key], "source": "live"} for ex, key in per_exchange.items() if key in ticks}
        # Stored bars exist for NSE cash only (the per-symbol tables), so only NC can be filled.
        if "NC" in per_exchange and "NC" not in by_segment and fills < MAX_FILLS:
            fills += 1
            last = await history.last_bar(symbol)
            if last is not None:
                by_segment["NC"] = {"ltp": last.close, "open": last.open, "high": last.high, "low": last.low,
                                    "source": "close", "asOf": last.time.isoformat(timespec="minutes")}
        if by_segment:
            prices[symbol] = by_segment
    return {"prices": prices, "watching": len(all_keys), "feed": feed.status()}


@router.get("/status")
async def status(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
    return request.app.state.feed.status()
