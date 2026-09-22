"""Sharekhan historical payload -> bars.

One tolerant parser shared by everything that reads history (equity download,
macro download, interval discovery, end-of-day reconciliation), so the readers
cannot drift apart in how they understand a payload.

Validated against real responses: `tradeDate` and `tradeTime` are separate
fields, dates are DAY-FIRST and not zero-padded ("24/7/2026"), and the volume
field is `qty`. The day-first reading is not a detail: an earlier loader read
"12/3/2026" as 3 December, which moved ~40% of the stored rows onto the wrong
date and put bars on Saturdays (see the repair notes in the inventory).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30), "IST")

_ARRAY_KEYS = ("data", "Data", "DATA", "response", "candles", "result")
_OPEN, _HIGH, _LOW, _CLOSE = ("open", "o", "openPrice"), ("high", "h", "highPrice"), \
    ("low", "l", "lowPrice"), ("close", "c", "closePrice")
_VOLUME = ("qty", "volume", "v", "vol", "quantity")      # Sharekhan calls it "qty"
_STAMP_KEYS = ("timestamp", "time", "datetime", "date", "t")
_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S",
            "%Y/%m/%d %H:%M:%S")


class BarParseError(ValueError):
    """The payload could not be read as bars; the message says why."""


@dataclass(frozen=True, slots=True)
class Bar:
    time: datetime          # naive IST wall-clock, the convention of every stored table
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True, slots=True)
class Sample:
    bars: int
    intraday: bool          # at least one bar carries a time other than midnight
    first: str | None
    last: str | None


def _array_in(node: Any) -> list[Any] | None:
    if not isinstance(node, dict):
        return None
    for key in _ARRAY_KEYS:
        value = node.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            inner = _array_in(value)
            if inner is not None:
                return inner
    return None


def _text(row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(row: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        value = row.get(key)
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            return float(value)
        try:
            return float(str(value).strip())
        except ValueError:
            continue
    return 0.0


def _stamp(row: dict[str, Any]) -> datetime | None:
    trade_date = _text(row, "tradeDate")
    if trade_date:
        trade_time = _text(row, "tradeTime") or "00:00:00"
        try:
            # strptime accepts unpadded fields, which the API sends.
            return datetime.strptime(f"{trade_date} {trade_time}", "%d/%m/%Y %H:%M:%S")
        except ValueError:
            pass                                         # fall through to the generic shapes
    for key in _STAMP_KEYS:
        value = row.get(key)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            seconds = value / 1000 if value >= 100_000_000_000 else value   # ms vs s
            try:
                return datetime.fromtimestamp(seconds, IST).replace(tzinfo=None)
            except (OverflowError, OSError, ValueError):
                continue
        text = str(value).strip()
        if not text:
            continue
        for shape in _FORMATS:
            try:
                return datetime.strptime(text, shape)
            except ValueError:
                pass
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return parsed.astimezone(IST).replace(tzinfo=None) if parsed.tzinfo else parsed
        except ValueError:
            pass
    return None


def parse_bars(payload: dict[str, Any] | None) -> list[Bar]:
    """All parsable bars, in the order given. Raises BarParseError with a reason
    when the body is empty or unrecognisable, which is more useful than "0 bars"."""
    if payload is None:
        raise BarParseError(
            "Sharekhan returned an empty or non-JSON body. This normally means the contract had no "
            "trades in the requested window (typically a thin or near-expiry contract).")
    rows = _array_in(payload)
    if rows is None:
        raise BarParseError(f"no bar array in response; keys={sorted(payload.keys())}")
    bars: list[Bar] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        when = _stamp(row)
        if when is None:
            continue
        bars.append(Bar(when, _number(row, _OPEN), _number(row, _HIGH), _number(row, _LOW),
                        _number(row, _CLOSE), int(_number(row, _VOLUME))))
    if not bars and rows:
        raise BarParseError(f"unrecognised bar fields; sample={rows[0]}")
    return bars


def sample(payload: dict[str, Any] | None) -> Sample:
    """Describe a payload without storing anything. Never raises.

    `intraday` is what interval discovery needs. Bar COUNT cannot tell a minute
    interval from a daily one -- Sharekhan serves daily bars since inception
    (thousands) but only a trailing window of intraday (fewer) -- whereas daily
    bars all carry 00:00:00.
    """
    try:
        bars = parse_bars(payload)
    except BarParseError:
        return Sample(0, False, None, None)
    if not bars:
        return Sample(0, False, None, None)
    times = [b.time for b in bars]
    intraday = any(t.hour or t.minute or t.second for t in times)
    return Sample(len(bars), intraday, min(times).isoformat(), max(times).isoformat())


@dataclass(frozen=True, slots=True)
class Plausibility:
    kept: list[Bar]
    future: int
    weekend: int


def plausible(bars: list[Bar], now: datetime) -> Plausibility:
    """Drop only what cannot be real.

    ONE hard rule: a trade cannot have happened in the future -- the signature of
    a day/month transposition, and true without exception.

    WEEKEND BARS ARE KEPT (counted, never discarded). The exchange does trade some
    weekends: Muhurat on Diwali, disaster-recovery Saturdays, a Budget on a
    Saturday. An earlier version dropped them and deleted six real sessions from
    HDFCBANK before anyone noticed. Public holidays need no rule: they show up as
    an absent date, not a wrong one.
    """
    kept: list[Bar] = []
    future = weekend = 0
    for bar in bars:
        if bar.time > now:
            future += 1
            continue
        if bar.time.weekday() >= 5:
            weekend += 1
        kept.append(bar)
    return Plausibility(kept, future, weekend)
