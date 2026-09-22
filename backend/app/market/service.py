"""Candles for one instrument: stored history merged with what is being built live.

Merge rule, and why. Stored bars are the OFFICIAL record (from Sharekhan's
historical API, corrected by the repair tool); live bars are built from a
socket that can drop messages. So for any bar that has finished, the stored one
wins when it exists. The bar still forming can only come from live ticks. Bars
that exist only live (today's session, before ingestion has run) are kept.

The same principle drives the end-of-day reconciliation planned for the session
consolidator: the live buffer is a witness, never the permanent record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .candles import Candle, CandleBuilder
from .history import HistoryReader
from .timeframes import bucket_end


@dataclass
class CandleSet:
    candles: list[Candle] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=lambda: {"database": 0, "live": 0})
    note: str | None = None


class CandleService:
    def __init__(self, builder: CandleBuilder, history: HistoryReader):
        self._builder = builder
        self._history = history

    async def candles(self, symbol: str, key: str, label: str, limit: int) -> CandleSet:
        live = self._builder.candles(key, label)
        stored, note = await self._history.candles(symbol, label, limit)
        now = self._builder.now()

        merged = {c.time: c for c in live}
        for bar in stored:
            if bucket_end(bar.time, label) <= now or bar.time not in merged:
                merged[bar.time] = bar
        ordered = sorted(merged.values(), key=lambda c: c.time)[-limit:]
        kept = {c.time for c in ordered}
        result = CandleSet(
            candles=ordered,
            sources={"database": sum(1 for b in stored if b.time in kept and merged[b.time] is b),
                     "live": sum(1 for b in live if b.time in kept and merged[b.time] is b)})
        # A note only matters when there is nothing else to show.
        result.note = note if not ordered else None
        return result
