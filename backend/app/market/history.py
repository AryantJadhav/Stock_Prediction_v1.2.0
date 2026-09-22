"""Stored candle history from the market database.

Each symbol has its own table of 1-minute bars, `symbol.lower()` with '&' removed
and every other non-alphanumeric stripped (BAJAJ-AUTO -> bajajauto,
M&M -> mm), created by the ingestion. That name rule must match the ingestion
exactly: a mismatch reads a table nothing writes to, and the symbol then looks
permanently empty.

The symbol comes from a request, so the table name is NORMALISED to [a-z0-9_]
before it is placed in SQL (identifiers cannot be parameterised) -- nothing a
client sends can alter the statement.

Higher timeframes are aggregated here from the 1-minute bars with the same
function the live builder uses, so stored and live candles are built the same way.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any

from ..db import Database, DatabaseUnavailable, TableMissing
from .candles import Candle, aggregate
from .timeframes import DAILY, SESSION_MINUTES, minutes_of

MAX_ROWS = 400_000     # ~1000 trading days of 1-minute bars; a hard ceiling on one query
_UNSAFE = re.compile(r"[^a-z0-9_]")


def table_for(symbol: str) -> str:
    """Table name for a symbol; mirrors the ingestion's rule exactly."""
    return _UNSAFE.sub("", symbol.lower().replace("&", ""))[:64]


class HistoryReader:
    def __init__(self, db: Database):
        self._db = db

    def rows_needed(self, label: str, limit: int) -> int:
        """1-minute rows to read for `limit` bars of `label`, plus one bar of
        slack so the oldest bar can be dropped if the cut lands inside it."""
        per_bar = SESSION_MINUTES if label == DAILY else minutes_of(label)
        return min(MAX_ROWS, (limit + 1) * per_bar)

    def _read(self, symbol: str, before: datetime | None, rows: int) -> list[dict[str, Any]]:
        table = table_for(symbol)
        if not table:
            return []
        sql = f"SELECT `date`, `open`, `high`, `low`, `close`, `volume` FROM `{table}`"
        params: list[Any] = []
        if before is not None:
            sql += " WHERE `date` < %s"
            params.append(before)
        sql += " ORDER BY `date` DESC LIMIT %s"
        params.append(rows)
        return self._db.query(sql, params)

    async def last_bar(self, symbol: str) -> Candle | None:
        """The most recent stored 1-minute bar, or None (no table, no rows, database down). Used to show
        the last known price when there is no live tick; the caller labels it as a stored close."""
        try:
            rows = await asyncio.to_thread(self._read, symbol, None, 1)
        except (TableMissing, DatabaseUnavailable):
            return None
        if not rows or not isinstance(rows[0]["date"], datetime):
            return None
        r = rows[0]
        return Candle(r["date"], float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
                      float(r["volume"] or 0), 1)

    async def candles(self, symbol: str, label: str, limit: int,
                      before: datetime | None = None) -> tuple[list[Candle], str | None]:
        """(candles oldest-first, note). `note` explains an empty or degraded
        result; a missing table or a down database is a note, not an exception."""
        rows_wanted = self.rows_needed(label, limit)
        try:
            rows = await asyncio.to_thread(self._read, symbol, before, rows_wanted)
        except TableMissing:
            return [], f"No stored history for {symbol}."
        except DatabaseUnavailable as error:
            return [], f"Stored history unavailable: {error}"

        minute = [Candle(r["date"], float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
                         float(r["volume"] or 0), 1)
                  for r in reversed(rows) if isinstance(r["date"], datetime)]
        bars = aggregate(minute, label)
        if len(rows) >= rows_wanted and len(bars) > 1:
            bars = bars[1:]      # the read was cut by row count, so the oldest bar may be partial
        return bars[-limit:], None if bars else f"No stored history for {symbol}."
