"""Symbol + exchange -> feed key, e.g. RELIANCE on NC -> "NC2885".

BSE codes come from company.bse_scrip_code when stored, because the BSE master
uses different codes for the same company and resolving by ticker alone is
unreliable there. Everything else comes from the (public) instrument master.

Results are cached for the life of the process: the mapping only changes when
Sharekhan lists or renames something, and the master itself is cached daily.
Reads `instruments` and `db` from the application state at call time, so they
can be swapped (tests, a reconnected database) without rebuilding the resolver.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

from ..db import DatabaseUnavailable

_SYMBOL = re.compile(r"^[A-Z0-9&_.\-]{1,32}$")
_EXCHANGE = re.compile(r"^[A-Z]{2}$")


def clean_symbol(raw: object) -> str | None:
    symbol = str(raw or "").strip().upper()
    return symbol if _SYMBOL.match(symbol) else None


def clean_exchange(raw: object) -> str | None:
    exchange = str(raw or "").strip().upper()
    return exchange if _EXCHANGE.match(exchange) else None


class FeedKeyResolver:
    def __init__(self, state: Any):
        self._state = state
        self.cache: dict[str, str] = {}

    async def key_for(self, symbol: str, exchange: str) -> str | None:
        cache_key = f"{exchange}|{symbol}"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        scrip: str | None = None
        if exchange == "BC":
            try:
                rows = await asyncio.to_thread(
                    self._state.db.query,
                    "SELECT bse_scrip_code FROM company WHERE symbol = %s AND bse_scrip_code IS NOT NULL "
                    "AND bse_scrip_code <> '' LIMIT 1", (symbol,))
                scrip = str(rows[0]["bse_scrip_code"]) if rows else None
            except DatabaseUnavailable:
                scrip = None   # not stored yet, or no database: fall back to the master
        if scrip is None:
            try:
                master = await self._state.instruments.symbols(exchange)
            except Exception:  # noqa: BLE001 - one unreachable master must not fail a whole screen
                return None
            scrip = master.get(symbol) or master.get(symbol.replace("_", "&"))
        if scrip is None:
            return None
        key = f"{exchange}{scrip}"
        self.cache[cache_key] = key
        return key
