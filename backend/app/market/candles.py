"""Candle building from live ticks.

Everything is built from ONE-MINUTE candles. Every other timeframe is an
aggregation of those, which is exact (open = first open, close = last close,
high/low = extremes, volume = sum) and means memory and CPU do not multiply by
the number of timeframes: a chart on 15m and another on 1h cost nothing extra
until they are looked at.

WHAT COUNTS AS A PRINT. A tick is not a trade: Sharekhan also sends a tick when
only the order book changes. A tick is a print when the cumulative day volume
(`qty`) has increased since the last tick -- the increase is that print's volume.
Instruments with no volume (indices) count a tick as a print when its price or
exchange timestamp changed. A depth-only tick must not touch a candle, or every
book update would look like a trade.

WHEN. Prints are placed by the exchange's own timestamp (`ltt`), not by when
the packet reached us, so a delayed or bunched delivery still lands in the
right bar. Falls back to the local clock only when `ltt` is absent.

FIRST TICK AFTER (RE)CONNECTING is a SNAPSHOT: the state as of some earlier
moment, delivered as if it were new. Two things would go wrong if it were
treated as a print: its old timestamp would create a stray one-tick bar in the
past, and the volume traded while we were disconnected would land in a single
bar. So it only sets the baseline, and updates the current bar's price only if
it is fresh. Volume for the gap is unknown and is left out rather than invented.

REPLACES the old aggregator, which sampled the feed once a second (missing the
high and low of anything faster) and stored the DAY'S CUMULATIVE volume as each
bar's volume despite its own comment saying the bar should hold the increase.

Only today's session is kept in memory. Earlier days come from the database.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable

from .timeframes import (DAILY, bucket_end, bucket_start, chart_time, in_session,
                         parse_exchange_time)

log = logging.getLogger(__name__)

FRESH_S = 90   # a snapshot tick this recent may update the current bar


@dataclass(slots=True)
class Candle:
    time: datetime               # bar start, naive IST
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    ticks: int = 0

    def copy(self) -> "Candle":
        return Candle(self.time, self.open, self.high, self.low, self.close, self.volume, self.ticks)

    def as_dict(self, *, closed: bool | None = None) -> dict[str, Any]:
        out = {"time": chart_time(self.time), "iso": self.time.isoformat(timespec="minutes"),
               "open": round(self.open, 4), "high": round(self.high, 4), "low": round(self.low, 4),
               "close": round(self.close, 4), "volume": round(self.volume), "ticks": self.ticks}
        if closed is not None:
            out["closed"] = closed
        return out


def aggregate(minute_candles: Iterable[Candle], label: str) -> list[Candle]:
    """Roll 1-minute candles up to `label`. Input must be in time order."""
    out: dict[datetime, Candle] = {}
    for c in minute_candles:
        start = bucket_start(c.time, label)
        if start is None:
            continue
        current = out.get(start)
        if current is None:
            out[start] = Candle(start, c.open, c.high, c.low, c.close, c.volume, c.ticks)
        else:
            current.high = max(current.high, c.high)
            current.low = min(current.low, c.low)
            current.close = c.close
            current.volume += c.volume
            current.ticks += c.ticks
    return list(out.values())


@dataclass(slots=True)
class BuildResult:
    updated: Candle | None = None                     # the 1m candle this tick changed
    closed: list[Candle] = field(default_factory=list)  # 1m candles this tick finished


@dataclass(slots=True)
class _KeyState:
    candles: list[Candle] = field(default_factory=list)
    source: str | None = None
    last_qty: float | None = None
    last_price: float | None = None
    last_ltt: datetime | None = None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class CandleBuilder:
    def __init__(self, now: Callable[[], datetime], on_close: Callable[[str, Candle], None] | None = None):
        self._now = now
        self._on_close = on_close
        self._state: dict[str, _KeyState] = {}
        self.stats = {"prints": 0, "depth_only": 0, "off_session": 0, "late": 0,
                      "baselines": 0, "stale_baselines": 0}

    def now(self) -> datetime:
        return self._now()

    def set_on_close(self, listener: Callable[[str, Candle], None] | None) -> None:
        self._on_close = listener

    def preload(self, key: str, candles: list[Candle]) -> bool:
        """Seed candles STRICTLY EARLIER than anything already tracked for `key` -- used both after a
        restart (the persisted live buffer) and to back-fill the stretch of the morning before this
        process started watching a symbol at all (`market/catchup.py`). Only ever extends the FRONT:
        a candle at or after whatever is already tracked is never touched or replaced, because live
        data always wins over anything persisted or fetched after the fact. A key with nothing
        tracked yet is simply seeded outright (the common case: nothing to be earlier than).

        The volume baseline is left unset, so the next tick re-baselines (the volume traded while
        the app was not watching is unknown and is not invented)."""
        if not candles:
            return False
        state = self._state.setdefault(key, _KeyState())
        cutoff = state.candles[0].time if state.candles else None
        earlier = sorted((c.copy() for c in candles if cutoff is None or c.time < cutoff), key=lambda c: c.time)
        if not earlier:
            return False
        state.candles = earlier + state.candles
        return True

    # ------------------------------------------------------------------ input

    def on_tick(self, key: str, row: dict[str, Any], source: str = "") -> BuildResult:
        """Feed one normalised tick. `source` identifies the connection it came
        from; a change of source (reconnect, moved lane) re-baselines the key."""
        price = _num(row.get("ltp"))
        if price is None or price <= 0:
            return BuildResult()
        now = self._now()
        state = self._state.setdefault(key, _KeyState())
        ltt = parse_exchange_time(row.get("ltt")) or parse_exchange_time(row.get("lastUpdatedTime"))
        when = ltt or now
        qty = _num(row.get("qty"))

        # A new trading day: yesterday's session is over, and the cumulative
        # volume restarts from zero.
        if state.candles and state.candles[-1].time.date() < when.date():
            self._finish_day(key, state)
        if state.last_ltt and state.last_ltt.date() < when.date():
            state.last_qty = None
            state.source = None

        rebaseline = state.source != source or state.last_qty is None
        delta = 0.0
        is_print = False
        if rebaseline:
            self.stats["baselines"] += 1
            # Fresh -> the price is current and may move the bar; volume unknown.
            is_print = abs((now - when).total_seconds()) <= FRESH_S
            if not is_print:
                self.stats["stale_baselines"] += 1
        elif qty is not None:
            if qty > state.last_qty:
                delta, is_print = qty - state.last_qty, True
            elif qty < state.last_qty:                       # counter reset: treat as baseline
                is_print = abs((now - when).total_seconds()) <= FRESH_S
        else:                                                # no volume field (indices)
            is_print = price != state.last_price or ltt != state.last_ltt

        state.source, state.last_price, state.last_ltt = source, price, ltt or state.last_ltt
        if qty is not None:
            state.last_qty = qty
        elif state.last_qty is None:
            state.last_qty = 0.0

        if not is_print:
            self.stats["depth_only"] += 0 if rebaseline else 1
            return BuildResult()
        return self._apply(key, state, price, delta, when)

    def _apply(self, key: str, state: _KeyState, price: float, delta: float, when: datetime) -> BuildResult:
        start = bucket_start(when, "1m")
        if start is None:                     # pre-open, close auction, or a special session
            self.stats["off_session"] += 1
            return BuildResult()
        result = BuildResult()
        current = state.candles[-1] if state.candles else None
        if current is not None and start < current.time:
            self.stats["late"] += 1           # older than the bar being built: not amended, counted
            return result
        self.stats["prints"] += 1
        if current is None or start > current.time:
            if current is not None:
                result.closed.append(current.copy())
            current = Candle(start, price, price, price, price, delta, 1)
            state.candles.append(current)
        else:
            current.high = max(current.high, price)
            current.low = min(current.low, price)
            current.close = price
            current.volume += delta
            current.ticks += 1
        result.updated = current
        self._emit_closed(key, result.closed)
        return result

    def _emit_closed(self, key: str, closed: list[Candle]) -> None:
        if self._on_close:
            for candle in closed:
                try:
                    self._on_close(key, candle)
                except Exception:  # noqa: BLE001 - a listener must never break the tick path
                    log.exception("candle close listener failed")

    def _finish_day(self, key: str, state: _KeyState) -> None:
        if state.candles:
            self._emit_closed(key, [state.candles[-1].copy()])
        state.candles.clear()

    # ----------------------------------------------------------------- output

    def minute_candles(self, key: str) -> list[Candle]:
        state = self._state.get(key)
        return [c.copy() for c in state.candles] if state else []

    def candles(self, key: str, label: str) -> list[Candle]:
        """Today's candles for `label`, the last one still forming."""
        state = self._state.get(key)
        if not state or not state.candles:
            return []
        if label == "1m":
            return [c.copy() for c in state.candles]
        return aggregate(state.candles, label)

    def forming(self, key: str, label: str) -> Candle | None:
        built = self.candles(key, label)
        return built[-1] if built else None

    def is_closed(self, candle: Candle, label: str) -> bool:
        return bucket_end(candle.time, label) <= self._now()

    def forget(self, key: str) -> None:
        self._state.pop(key, None)

    def tracked(self) -> list[str]:
        return sorted(self._state)
