"""The single authority on whether the market is open.

Everything else asks this rather than checking the time itself. Session hours
appear in the candle builder, the scheduler, the price feed and the model input
path; four copies of "is it after 09:15" drift the first time a half-day or a
holiday appears, and the drift is silent -- data simply stops or starts at the
wrong moment.

Holidays live in the `market_holiday` table rather than in code, because the NSE
calendar changes every year and cannot be derived. An empty table means "no
holidays": a holiday is then treated as a quiet trading day, which is wrong but
harmless -- the feed simply produces no ticks.

The set is loaded ASYNCHRONOUSLY (`refresh_holidays`) and read synchronously.
The old backend queried the database from inside the tick path; here a database
outage can never make the clock slow or make the market look permanently shut.
"""
from __future__ import annotations

import asyncio
import logging
import time as _time
from datetime import date, datetime, time, timedelta
from typing import Any, Callable

from ..db import Database, DatabaseUnavailable
from .timeframes import SESSION_CLOSE, SESSION_OPEN

log = logging.getLogger(__name__)

# Post-close housekeeping window; the session counts as "settled" after this.
SETTLED = time(15, 40)

BEFORE_OPEN, OPEN, CLOSING, CLOSED, HOLIDAY = "BEFORE_OPEN", "OPEN", "CLOSING", "CLOSED", "HOLIDAY"


class MarketClock:
    def __init__(self, now: Callable[[], datetime], db: Database | None = None, retry_seconds: float = 60.0):
        self._now = now
        self._db = db
        self._holidays: set[date] = set()
        self._loaded_on: date | None = None
        self._retry_seconds = retry_seconds
        self._next_try = 0.0
        self._loading = False

    def now(self) -> datetime:
        return self._now()

    # --------------------------------------------------------------- holidays

    async def refresh_holidays(self, force: bool = False) -> None:
        """Reload once a day. Never raises: on failure the previous set stays.

        A failure is not retried for `retry_seconds`, and never while a load is
        already running. Callers poll this every second; without the pause, a
        database that is down would get a new blocked connection attempt (each one
        holding a worker thread for its full connect timeout) every second.
        """
        today = self._now().date()
        if self._db is None or self._loading:
            return
        if not force and (self._loaded_on == today or _time.monotonic() < self._next_try):
            return
        self._loading = True
        try:
            await asyncio.to_thread(self._load)
            self._loaded_on, self._next_try = today, 0.0
        except DatabaseUnavailable as error:
            # Weekends still apply; a missed holiday costs an empty session.
            self._next_try = _time.monotonic() + self._retry_seconds
            log.warning("Could not load market holidays (will retry in %.0fs): %s", self._retry_seconds, error)
        finally:
            self._loading = False

    def _load(self) -> None:
        assert self._db is not None
        self._db.execute("CREATE TABLE IF NOT EXISTS market_holiday ("
                         "holiday_date DATE PRIMARY KEY, description VARCHAR(128)"
                         ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")
        rows = self._db.query("SELECT holiday_date FROM market_holiday")
        self._holidays = {r["holiday_date"] for r in rows if isinstance(r["holiday_date"], date)}

    def set_holidays(self, days: set[date]) -> None:
        self._holidays = set(days)
        self._loaded_on = self._now().date()

    # ------------------------------------------------------------------ state

    def is_trading_day(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self._holidays

    def state_at(self, moment: datetime) -> str:
        if not self.is_trading_day(moment.date()):
            return HOLIDAY
        t = moment.time()
        if t < SESSION_OPEN:
            return BEFORE_OPEN
        if t < SESSION_CLOSE:
            return OPEN
        if t < SETTLED:
            return CLOSING
        return CLOSED

    def state(self) -> str:
        return self.state_at(self._now())

    def is_open(self) -> bool:
        return self.state() == OPEN

    def use_live_data(self) -> bool:
        """True when live prices are the right source; False means use stored bars."""
        return self.state() in (OPEN, CLOSING)

    def minutes_remaining(self) -> int:
        if not self.use_live_data():
            return 0
        now = self._now()
        return max(0, int((datetime.combine(now.date(), SESSION_CLOSE) - now).total_seconds() // 60))

    def last_completed_bar(self, minutes: int) -> datetime:
        """The last bar boundary that has definitely CLOSED.

        At 10:07 the 10:00-10:15 bar is still forming. A model trained on
        completed bars must not be fed a partial one: the final candle would be a
        different kind of object from anything it has seen, and nothing raises.
        """
        now = self._now()
        session_open = datetime.combine(now.date(), SESSION_OPEN)
        reference = datetime.combine(now.date(), SESSION_CLOSE) if now.time() > SESSION_CLOSE else now
        if reference < session_open:
            return session_open
        elapsed = int((reference - session_open).total_seconds() // 60)
        return session_open + timedelta(minutes=(elapsed // minutes) * minutes)

    def previous_trading_day(self, day: date) -> date:
        day -= timedelta(days=1)
        while not self.is_trading_day(day):
            day -= timedelta(days=1)
        return day

    def describe(self) -> dict[str, Any]:
        now = self._now()
        return {"now": now.isoformat(timespec="seconds"), "state": self.state(),
                "tradingDay": self.is_trading_day(now.date()), "useLiveData": self.use_live_data(),
                "minutesRemaining": self.minutes_remaining(), "holidaysLoaded": len(self._holidays)}
