"""Instrument master: ticker <-> scrip code, per exchange.

Sharekhan addresses instruments by numeric scrip code, not ticker, so every
historical pull and every live subscription needs this mapping first.

The master is public (needs no login) and changes at most daily, so each
exchange is fetched once and cached; `refresh=True` refetches. Fetches are
serialised per exchange so two screens asking at once cost one download.

Exchange codes, from Sharekhan's documentation:
  NC = NSE equity   BC = BSE equity   RN = NSE currency   NF = NSE F&O   MX = MCX
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from ..errors import AppError
from .client import SharekhanClient

# Only cash segments identify an instrument by ticker alone. On RN / MX / NF one
# symbol has MANY contracts (one per expiry): measured on the live master, RN has
# 11,106 rows but 22 symbols, MX 30,997 rows / 44 symbols, NF 80,950 / 217. A
# symbol -> code map there would silently return an arbitrary contract, so it is
# refused; contract selection (near-month, roll buffer) belongs to the macro step.
CASH_EXCHANGES = ("NC", "BC")

_CONTAINER_KEYS = ("data", "Data", "DATA", "response", "scripts", "result")
_SYMBOL_FIELDS = ("tradingSymbol", "trading_symbol", "symbol", "scripName", "scrip_name")
_CODE_FIELDS = ("scripCode", "scrip_code", "scripcode", "token", "symbolToken")


def rows_of(payload: Any) -> list[dict[str, Any]] | None:
    """The instrument array, wherever the payload keeps it."""
    if isinstance(payload, list):
        return payload if payload and isinstance(payload[0], dict) else None
    if not isinstance(payload, dict):
        return None
    for key in _CONTAINER_KEYS:
        inner = rows_of(payload.get(key))
        if inner is not None:
            return inner
    return None


def _first(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def symbol_map(rows: list[dict[str, Any]]) -> dict[str, str]:
    """UPPERCASE trading symbol -> scrip code.

    When a symbol appears more than once (real example: BHARATBOND-APR25 has two
    codes), the EQ row wins and otherwise the first, so the result is
    deterministic instead of depending on which row happened to come last.
    """
    chosen: dict[str, tuple[bool, str]] = {}
    for row in rows:
        symbol, code = _first(row, _SYMBOL_FIELDS), _first(row, _CODE_FIELDS)
        if not symbol or not code:
            continue
        key = symbol.upper()
        is_eq = str(row.get("instType", "")).upper() == "EQ"
        if key not in chosen or (is_eq and not chosen[key][0]):
            chosen[key] = (is_eq, code)
    return {symbol: code for symbol, (_, code) in chosen.items()}


@dataclass(frozen=True)
class Resolution:
    exchange: str
    total: int
    resolved: dict[str, str]
    missing: list[str]
    matched_via_ampersand: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {"exchange": self.exchange, "total": self.total, "resolved": self.resolved,
                "missing": self.missing, "matchedViaAmpersand": self.matched_via_ampersand}


class InstrumentMaster:
    def __init__(self, client: SharekhanClient):
        self._client = client
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._symbols: dict[str, dict[str, str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def cached(self) -> list[str]:
        return sorted(self._rows)

    async def rows(self, exchange: str, refresh: bool = False) -> list[dict[str, Any]]:
        code = exchange.strip().upper()
        lock = self._locks.setdefault(code, asyncio.Lock())
        async with lock:
            if refresh or code not in self._rows:
                payload = await self._client.master(code)
                rows = rows_of(payload)
                if rows is None:
                    raise AppError(502, f"Could not find an instrument list in Sharekhan's master for "
                                        f"{code} (payload fields: {sorted(payload.keys())}).")
                mapping = symbol_map(rows)
                if not mapping:
                    raise AppError(502, f"Sharekhan's master for {code} had {len(rows)} rows but none with a "
                                        f"recognisable symbol and scrip code. Sample row: {rows[0]}")
                self._rows[code], self._symbols[code] = rows, mapping
            return self._rows[code]

    @staticmethod
    def _require_cash(exchange: str) -> str:
        code = exchange.strip().upper()
        if code not in CASH_EXCHANGES:
            raise AppError(400, f"{code} lists futures/options: one symbol has many contracts (one per "
                                "expiry), so a symbol does not identify a scrip code. Symbol lookup is "
                                f"available for {' and '.join(CASH_EXCHANGES)}; derivatives need contract "
                                "selection.")
        return code

    async def symbols(self, exchange: str, refresh: bool = False) -> dict[str, str]:
        self._require_cash(exchange)
        await self.rows(exchange, refresh)
        return self._symbols[exchange.strip().upper()]

    async def resolve(self, exchange: str, requested: list[str]) -> Resolution:
        """Resolve tickers, reporting misses instead of silently dropping them.

        A symbol absent from the master is a real signal -- delisted, renamed, or
        not traded on that exchange -- and a silently short result would later
        surface as a confusing "no data" for that stock.
        """
        master = await self.symbols(exchange)
        resolved: dict[str, str] = {}
        missing: list[str] = []
        via: dict[str, str] = {}
        for raw in requested:
            key = (raw or "").strip().upper()
            if key in master:
                resolved[key] = master[key]
                continue
            # Underscore -> ampersand fallback. The model branches sanitise
            # tickers for MLflow (which rejects '&'), so they arrive as M_M /
            # J_KBANK while the master holds M&M / J&KBANK. Tried only after an
            # exact match fails, only when the '&' form really exists, and always
            # reported back -- so it can never fabricate a match invisibly.
            if "_" in key:
                ampersand = key.replace("_", "&")
                if ampersand in master:
                    resolved[key], via[key] = master[ampersand], ampersand
                    continue
            missing.append(raw)
        return Resolution(exchange.strip().upper(), len(master), resolved, missing, via)
