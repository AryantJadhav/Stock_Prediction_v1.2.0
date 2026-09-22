"""End-of-day consolidation: official bars in, live buffer compared, buffer cleared.

The important decision is what becomes PERMANENT. The obvious design copies the
live buffer into the market database, and it is wrong: those bars were assembled
from a WebSocket that can drop messages, reconnect, or miss the first prints after
a halt, and once promoted whatever the feed missed is baked in with nothing left to
compare against. So the official historical API is the record and the live buffer
only a witness. The differences are written as a daily feed-quality report, which
over weeks says how far the live path can be trusted -- a question that matters
once a model runs intraday.

Differences from the old backend:
* The old "store the official bars" step was an empty stub that returned a count, so
  the official data was never actually stored. Here it goes through the same
  INSERT IGNORE path as the normal download.
* Only symbols whose official data actually landed are cleared. The old code kept
  or cleared the whole buffer at once, so one failed symbol either blocked cleanup
  for everyone or (worse) discarded the only record of the failed one.
* Nothing is deleted at 09:10. A day whose reconciliation failed can still be
  reconciled later (the official window covers ~7-10 sessions), so old rows are
  reported, not thrown away.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..errors import AppError
from .historical import HistoricalIngest, _is_fatal

log = logging.getLogger(__name__)

TOLERANCE = 0.0005            # 5 basis points
RUN_AT = time(18, 0)          # after the exchange record has settled, before the token dies at midnight
GIVE_UP_AT = time(23, 45)
RETRY_S = 300
MAX_PROBLEMS = 50


class Reconciler:
    def __init__(self, *, store, ingest: HistoricalIngest, probe, clock, now: Callable[[], datetime],
                 broker_usable: Callable[[], bool], scrip_of: Callable[[str], Awaitable[Any]],
                 company_id_of: Callable[[str], int | None], report_dir: Path,
                 poll_seconds: float = 30.0):
        self._store, self._ingest, self._probe, self._clock, self._now = store, ingest, probe, clock, now
        self._usable, self._scrip_of, self._company_id_of = broker_usable, scrip_of, company_id_of
        self._report_dir, self._poll = report_dir, poll_seconds
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._done_day: date | None = None
        self._next_try = 0.0
        self.last_report: dict[str, Any] | None = None

    # ---------------------------------------------------------------- scheduling

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop(), name="reconciler")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001
                log.warning("reconciler: %s", error)
            await asyncio.sleep(self._poll)

    async def tick(self) -> dict[str, Any] | None:
        """One scheduling decision; returns the report when it ran the consolidation."""
        now = self._now()
        today = now.date()
        if self._done_day == today or not self._clock.is_trading_day(today):
            return None
        if now.time() < RUN_AT:
            return None
        loop_time = asyncio.get_running_loop().time()
        if loop_time < self._next_try:
            return None
        report = await self.run(today)
        finished = report["status"] in ("ok", "nothing_buffered")
        if finished or now.time() >= GIVE_UP_AT:
            self._done_day = today
            await asyncio.to_thread(self._write_report, today, report)
        else:
            # No session yet / incomplete: try again. Kept in the buffer meanwhile.
            self._next_try = loop_time + RETRY_S
        return report

    # ------------------------------------------------------------------- the run

    async def run(self, day: date) -> dict[str, Any]:
        async with self._lock:
            report = await self._run(day)
            self.last_report = report
            return report

    async def _run(self, day: date) -> dict[str, Any]:
        report: dict[str, Any] = {"date": day.isoformat()}
        try:
            symbols = await asyncio.to_thread(self._store.live_symbols, day)
        except Exception as error:  # noqa: BLE001
            report.update(status="database_unavailable", detail=str(error), bufferCleared=False)
            return report
        report["symbolsBuffered"] = len(symbols)
        if not symbols:
            report["status"] = "nothing_buffered"
            return report
        if not self._usable():
            report.update(status="no_broker_session", bufferCleared=False)     # the buffer is the only copy
            return report
        interval = await self._probe.stored()
        if not interval:
            report.update(status="no_interval_known", bufferCleared=False)
            return report

        fetched = stored = compared = mismatched = missing_official = extra_live = official_total = 0
        problems: list[dict[str, Any]] = []
        cleared: list[str] = []
        kept: list[str] = []

        for symbol in symbols:
            try:
                scrip = await self._scrip_of(symbol)
                if scrip is None:
                    raise AppError(404, "not in the instrument master")
                written, bars = await self._ingest.ingest_official_day(
                    symbol, str(scrip), await asyncio.to_thread(self._company_id_of, symbol), interval)
            except Exception as error:  # noqa: BLE001
                if _is_fatal(error):
                    report.update(status="stopped", detail=getattr(error, "message", str(error)),
                                  bufferCleared=False, keptSymbols=len(symbols) - len(cleared))
                    return report
                kept.append(symbol)
                problems.append({"symbol": symbol, "issue": "fetch_failed",
                                 "detail": getattr(error, "message", None) or str(error)})
                await asyncio.sleep(0.12)
                continue
            official = {b.time: b.close for b in bars if b.time.date() == day}
            if not official:
                kept.append(symbol)
                missing_official += 1
                continue
            fetched += 1
            stored += written
            official_total += len(official)
            live = await asyncio.to_thread(self._store.live_bars, symbol, day)
            for row in live:
                stamp = row["bar_time"]
                close = official.get(stamp)
                if close is None:
                    extra_live += 1                 # the feed saw a bar the exchange record does not have
                    if len(problems) < MAX_PROBLEMS:
                        problems.append({"symbol": symbol, "issue": "extra_live_bar", "bar": stamp.isoformat()})
                    continue
                compared += 1
                live_close = float(row["close"])
                drift = abs(live_close - close) / max(close, 1e-9)
                if drift > TOLERANCE:
                    mismatched += 1
                    if len(problems) < MAX_PROBLEMS:
                        problems.append({"symbol": symbol, "issue": "close_mismatch", "bar": stamp.isoformat(),
                                         "live": live_close, "official": close, "driftBps": round(drift * 10000)})
            cleared.append(symbol)
            await asyncio.sleep(0.12)

        # Completeness is the number the live path is judged on: of the minutes the exchange
        # recorded, how many did the feed see at all.
        report.update(symbolsFetched=fetched, barsStored=stored, officialBars=official_total,
                      barsCompared=compared, barsMismatched=mismatched, extraLiveBars=extra_live,
                      agreementRate=None if not compared else round((1 - mismatched / compared) * 100, 2),
                      feedCompleteness=None if not official_total else round(compared / official_total * 100, 2),
                      symbolsMissingOfficialData=missing_official, problems=problems)
        if cleared:
            await asyncio.to_thread(self._store.clear_live_bars_for_day, cleared, day)
        report["symbolsCleared"] = len(cleared)
        report["symbolsKept"] = kept
        report["bufferCleared"] = bool(cleared) and not kept
        report["status"] = "ok" if not kept else "kept_buffer_incomplete_official_data"
        return report

    def _write_report(self, day: date, report: dict[str, Any]) -> None:
        try:
            path = self._report_dir / "reconciliation" / f"{day.isoformat()}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        except OSError as error:
            log.warning("could not write the reconciliation report: %s", error)

    async def run_and_write(self, day: date) -> dict[str, Any]:
        report = await self.run(day)
        await asyncio.to_thread(self._write_report, day, report)
        return report

    def status(self) -> dict[str, Any]:
        return {"doneToday": self._done_day == self._now().date(), "lastReport": self.last_report}
