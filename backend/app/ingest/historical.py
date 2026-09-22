"""The historical download: macro instruments first, then every company.

SCOPE LIMIT, stated plainly: Sharekhan serves end-of-day data since inception but
only the last ~7-10 trading days of intraday. A one-minute "download all history"
is not possible through this API; each run fetches the trailing window, and
running it regularly is what accumulates depth. The gap in stored history is
filled by the same mechanism (INSERT IGNORE against UNIQUE(date)).

One request at a time with a short pause between them: Sharekhan documents no
call limit, so the pause is caution, not a published requirement.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from typing import Any, Awaitable, Callable

from ..broker.client import Credentials, SharekhanClient
from ..db import DatabaseUnavailable
from ..errors import AppError
from .bars import BarParseError, parse_bars, plausible
from .jobs import Job, JobProgress
from .macro import discover
from .probe import IntervalProbe
from .store import MarketStore

log = logging.getLogger(__name__)

EQUITY_DELAY_S = 0.12
MACRO_DELAY_S = 0.25
TOKEN_REJECTED = "broker_token_rejected"


class FatalIngestError(Exception):
    """Something that will fail identically for every remaining symbol (a dead token,
    a database outage). The run stops instead of recording hundreds of the same failure."""


def _is_fatal(error: Exception) -> bool:
    return (isinstance(error, AppError) and (error.code == TOKEN_REJECTED or error.status == 428)) \
        or isinstance(error, DatabaseUnavailable)


class HistoricalIngest:
    def __init__(self, *, client: SharekhanClient, store: MarketStore, probe: IntervalProbe,
                 credentials: Callable[[], Credentials], masters: Callable[[str], Awaitable[list[dict[str, Any]]]],
                 query: Callable[[str], list[dict[str, Any]]], now: Callable[[], datetime],
                 today: Callable[[], date] | None = None,
                 equity_delay: float = EQUITY_DELAY_S, macro_delay: float = MACRO_DELAY_S):
        self._client, self._store, self._probe = client, store, probe
        self._credentials, self._masters, self._query, self._now = credentials, masters, query, now
        self._today = today or (lambda: now().date())
        self._equity_delay, self._macro_delay = equity_delay, macro_delay
        self.equity = Job("historical-ingest", "symbols")
        self.macro = Job("macro-ingest", "instruments")

    # ------------------------------------------------------------- interval

    async def resolve_interval(self, requested: str | None, progress: JobProgress | None = None) -> str:
        """Explicit, else the stored one, else discovered now. The first run works it out and
        every run after reuses it."""
        if requested and requested.strip() and requested.strip().lower() != "auto":
            return requested.strip()
        known = await self._probe.stored()
        if known:
            return known
        if progress:
            # Probing fetches a full daily history plus several minute pulls and can take a
            # minute. Say so: a silent gap before the first symbol reads as "the button did nothing".
            progress.phase = "Working out which interval Sharekhan accepts (first run only)..."
        result = await self._probe.probe()
        if result.chosen is None:
            # Abort rather than guess: the old fallback sent 519 requests already known to be rejected.
            raise RuntimeError(result.warning or "No minute interval accepted by Sharekhan.")
        return result.chosen

    # -------------------------------------------------------------- one symbol

    async def _bars(self, exchange: str, scrip: str, interval: str, label: str):
        payload = await self._client.historical(exchange, scrip, interval, self._credentials())
        try:
            bars = parse_bars(payload)
        except BarParseError as error:
            raise RuntimeError(str(error)) from None
        checked = plausible(bars, self._now())
        if checked.future:
            log.warning("%s: dropped %d future-dated bars of %d (a trade cannot happen tomorrow; the signature "
                        "of a day/month transposition)", label, checked.future, len(bars))
        if checked.weekend:
            log.info("%s: %d weekend-dated bars kept (expected around Diwali Muhurat, disaster-recovery "
                     "Saturdays, a Budget Saturday)", label, checked.weekend)
        return checked.kept

    async def ingest_symbol(self, symbol: str, scrip: str, company_id: int | None, interval: str) -> int:
        """Bars actually written (already-stored minutes are ignored by the database)."""
        bars = await self._bars("NC", scrip, interval, symbol)
        if not bars:
            return 0

        def write() -> int:
            table = self._store.ensure_equity_table(symbol)
            # company_id is stamped on every row: the table name is not reversible ("M&M" -> "mm")
            # so this is what lets a query join across symbols.
            return self._store.insert_bars(table, bars, owner_column="company_id", owner_id=company_id)

        return await asyncio.to_thread(write)

    async def ingest_official_day(self, symbol: str, scrip: str, company_id: int | None,
                                  interval: str) -> tuple[int, list]:
        """Used by the end-of-day reconciliation: same path as the normal download, so there is
        exactly one place that knows the table naming. Returns (written, bars fetched)."""
        bars = await self._bars("NC", scrip, interval, symbol)
        if not bars:
            return 0, []

        def write() -> int:
            table = self._store.ensure_equity_table(symbol)
            return self._store.insert_bars(table, bars, owner_column="company_id", owner_id=company_id)

        return await asyncio.to_thread(write), bars

    # ---------------------------------------------------------------- equities

    def start(self, interval: str | None = "auto") -> bool:
        return self.equity.start(lambda progress: self._run_all(progress, interval), "Starting...")

    async def _run_all(self, progress: JobProgress, requested: str | None) -> None:
        interval = await self.resolve_interval(requested, progress)
        # Commodities, currencies and indices FIRST: ~70 instruments, a couple of minutes, and the
        # part most likely to be forgotten. Gaps in these series cannot be backfilled later because
        # Sharekhan only serves a trailing window.
        progress.phase = "Downloading commodities, currencies and indices..."
        if not self.macro.running:            # a standalone macro run in progress is left alone
            self.macro.progress.reset("Reading instrument masters...")
            try:
                await self._run_macro(self.macro.progress, interval)
            except FatalIngestError as error:
                progress.finish("failed", str(error))          # a dead token fails every symbol too
                return
            except Exception as error:  # noqa: BLE001 - never block the equity download on the macro set
                log.warning("macro download failed: %s", error)
                self.macro.progress.finish("failed", str(error))

        try:
            rows = await asyncio.to_thread(
                self._query, "SELECT company_id, symbol, scrip_code FROM company "
                             "WHERE scrip_code IS NOT NULL AND scrip_code <> '' ORDER BY symbol")
        except DatabaseUnavailable as error:
            progress.finish("failed", f"Could not read the company table: {error}")
            return
        progress.total, progress.completed = len(rows), 0
        progress.phase = f"Downloading {interval} bars"
        for row in rows:
            symbol, scrip = str(row["symbol"]), str(row["scrip_code"])
            progress.current = symbol
            try:
                progress.inserted += await self.ingest_symbol(symbol, scrip, row["company_id"], interval)
            except Exception as error:  # noqa: BLE001
                if _is_fatal(error):
                    progress.finish("failed", f"Stopped at {symbol}: {getattr(error, 'message', error)}")
                    return
                progress.fail(symbol, getattr(error, "message", None) or str(error))
            progress.completed += 1
            await asyncio.sleep(self._equity_delay)
        progress.finish("done")

    # ------------------------------------------------------------------- macro

    def start_macro(self, interval: str | None = None) -> bool:
        return self.macro.start(lambda progress: self._run_macro_job(progress, interval),
                                "Reading instrument masters...")

    async def _run_macro_job(self, progress: JobProgress, requested: str | None) -> None:
        interval = requested if requested and requested.lower() != "auto" else await self._probe.stored()
        if not interval:
            progress.finish("failed", "No minute interval has been established yet. Run the stock download "
                                      "first, which discovers and stores it.")
            return
        try:
            await self._run_macro(progress, interval)
        except FatalIngestError:
            pass                                  # already recorded on `progress`

    async def refresh_registry(self) -> list[dict[str, Any]]:
        """Resolve today's instrument set into the registry without downloading."""
        masters = {ex: await self._masters(ex) for ex in ("MX", "RN", "NC", "BC")}
        found = discover(masters, self._today())
        if not found:
            raise RuntimeError("No commodities, currencies or indices matched. The instrument master format "
                               "may have changed.")
        registry = await asyncio.to_thread(self._store.sync_registry, found)
        return registry

    async def _run_macro(self, own: JobProgress, interval: str) -> None:
        """Download the macro set, reporting on `own`. Raises FatalIngestError for a problem that
        would fail every instrument (dead token, database down) so a caller can stop."""
        try:
            masters = {ex: await self._masters(ex) for ex in ("MX", "RN", "NC", "BC")}
            found = discover(masters, self._today())
            if not found:
                own.finish("failed", "No commodities, currencies or indices matched. The Sharekhan session may "
                                     "have expired, or the instrument master format has changed.")
                return
            registry = await asyncio.to_thread(self._store.sync_registry, found)
        except Exception as error:  # noqa: BLE001
            own.finish("failed", f"Could not read instrument masters: {getattr(error, 'message', error)}")
            if _is_fatal(error):
                raise FatalIngestError(own.error) from None
            return
        ids = {(r["category"], r["symbol"]): int(r["instrument_id"]) for r in registry}
        own.total, own.completed, own.inserted, own.failed = len(found), 0, 0, 0
        own.phase = "Downloading macro instruments"
        for item in found:
            own.current = item["symbol"]
            try:
                bars = await self._bars(item["exchange"], item["scripCode"], interval, item["symbol"])
                if bars:
                    def write(item=item, bars=bars) -> int:
                        table = self._store.ensure_macro_table(item["table"])
                        return self._store.insert_bars(table, bars, owner_column="instrument_id",
                                                       owner_id=ids.get((item["category"], item["symbol"])),
                                                       contract_expiry=item["expiry"])
                    own.inserted += await asyncio.to_thread(write)
            except Exception as error:  # noqa: BLE001
                if _is_fatal(error):
                    own.finish("failed", f"Stopped at {item['symbol']}: {getattr(error, 'message', error)}")
                    raise FatalIngestError(own.error) from None
                own.fail(item["symbol"], getattr(error, "message", None) or str(error))
            own.completed += 1
            await asyncio.sleep(self._macro_delay)
        own.finish("done")
