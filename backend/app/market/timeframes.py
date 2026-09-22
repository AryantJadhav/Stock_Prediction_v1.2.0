"""Timeframes, session hours and time conventions for candles.

All times here are NAIVE India time (IST). The exchange, the database and the
UI's intent are all wall-clock India time, and the app never needs another
zone, so carrying tzinfo around would only invite conversion mistakes.

Session: NSE/BSE continuous trading 09:15-15:30. Pre-open (09:00-09:15) is an
auction and is excluded on purpose: its prints are not continuous trades, and
bars built from them do not resemble anything in the training data. The close
auction (15:30-15:40) is excluded for the same reason.

Bars are anchored to the session OPEN, not to the clock hour, so a 1h bar is
09:15-10:15 and a 45m bar is 09:15-10:00. The last bar of the day can therefore
be partial (a 1h bar starting 15:15 holds 15 minutes). This matches how the
previous backend anchored bars (MarketClock.lastCompletedBar).

Chart time. The chart library treats a numeric time as UTC and labels the axis
with it. To make the axis read India wall-clock time (09:15, not 03:45) the
wall-clock value is encoded as if it were UTC: `chart_time`. It is a display
convention, NOT a real epoch; `iso` on each candle carries the plain string.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
SESSION_MINUTES = 375

# label -> minutes. "1d" is handled separately: one bar per trading day.
INTRADAY: dict[str, int] = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "45m": 45, "1h": 60}
DAILY = "1d"
TIMEFRAMES: tuple[str, ...] = (*INTRADAY, DAILY)


def now_ist() -> datetime:
    """Current India wall-clock time, naive (see module docstring)."""
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None)


def is_timeframe(label: str) -> bool:
    return label in INTRADAY or label == DAILY


def minutes_of(label: str) -> int:
    """Bar length in minutes; a day counts as one full session."""
    return SESSION_MINUTES if label == DAILY else INTRADAY[label]


def _open_of(day: date) -> datetime:
    return datetime.combine(day, SESSION_OPEN)


def _close_of(day: date) -> datetime:
    return datetime.combine(day, SESSION_CLOSE)


def in_session(moment: datetime) -> bool:
    return SESSION_OPEN <= moment.time() < SESSION_CLOSE


def bucket_start(moment: datetime, label: str) -> datetime | None:
    """Start of the bar that `moment` falls in, or None outside the session."""
    if not in_session(moment):
        return None
    if label == DAILY:
        return datetime.combine(moment.date(), time.min)
    length = INTRADAY[label]
    elapsed = int((moment - _open_of(moment.date())).total_seconds() // 60)
    return _open_of(moment.date()) + timedelta(minutes=(elapsed // length) * length)


def bucket_end(start: datetime, label: str) -> datetime:
    """When the bar closes: its nominal length, cut off at the session close."""
    close = _close_of(start.date())
    if label == DAILY:
        return close
    return min(start + timedelta(minutes=INTRADAY[label]), close)


def chart_time(moment: datetime) -> int:
    """Wall-clock India time encoded as a UTC epoch (see module docstring)."""
    return int(moment.replace(tzinfo=timezone.utc).timestamp())


def parse_exchange_time(text: object) -> datetime | None:
    """Sharekhan's tick timestamps: 'dd/MM/yyyy HH:mm:ss', day first.

    The day-first order is not a guess: reading these month-first is exactly the
    bug that put ~40% of the historical rows on the wrong date.
    """
    if not isinstance(text, str):
        return None
    try:
        return datetime.strptime(text.strip(), "%d/%m/%Y %H:%M:%S")
    except ValueError:
        return None
