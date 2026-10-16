"""Downloads, universe management and the live-recording session.

Long jobs (a full download is many minutes) start here and return at once; the
screen polls `progress`. Every route needs an app session. The routes that spend
broker calls also need a live Sharekhan session and say so (428) instead of
starting a run that would fail on its first request.
"""
from __future__ import annotations

import asyncio
import re
from datetime import date, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from ..auth.deps import current_user
from ..broker.client import Credentials
from ..db import DatabaseUnavailable
from ..errors import AppError
from ..ingest.bars import BarParseError, parse_bars, sample
from ..ingest.livebars import MAX_SYMBOLS
from ..ingest.universe import scan

_EXCHANGE = re.compile(r"^[A-Z]{2}$")
_SCRIP = re.compile(r"^[0-9]{1,12}$")
_INTERVAL = re.compile(r"^[A-Za-z0-9_]{1,20}$")
_SYMBOL = re.compile(r"^[A-Za-z0-9&._-]{1,32}$")


class WatchBody(BaseModel):
    # Module level on purpose: with `from __future__ import annotations` FastAPI resolves a body model by
    # name, and a class defined inside build_routers() is invisible to it (the body silently became a
    # required query parameter and every request answered 422).
    symbols: list[str] = Field(default_factory=list, max_length=MAX_SYMBOLS)


def require_credentials(request: Request) -> Credentials:
    creds = request.app.state.broker.credentials()
    if creds is None or not creds.access_token:
        raise AppError(428, "Connect the Sharekhan session first: this needs a live broker login (the token "
                            "expires at midnight IST).", code="broker_not_connected")
    return creds


async def _db(call, *args):
    try:
        return await asyncio.to_thread(call, *args)
    except DatabaseUnavailable as error:
        raise AppError(503, f"Market database unavailable: {error}", code="database_unavailable") from error


def _interval(value: str | None) -> str:
    text = (value or "auto").strip()
    if not _INTERVAL.match(text):
        raise AppError(400, "Interval must be letters, digits or underscore (or 'auto').")
    return text


def build_routers() -> list[APIRouter]:
    ingest = APIRouter(prefix="/api/ingest", tags=["ingest"])
    macro = APIRouter(prefix="/api/macro", tags=["macro"])
    universe = APIRouter(prefix="/api/universe", tags=["universe"])
    session = APIRouter(prefix="/api/session", tags=["session"])

    # ------------------------------------------------------------- historical

    @ingest.post("/probe-interval")
    async def probe_interval(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Re-run interval discovery; shows what every candidate returned, which makes it plain
        whether the account has no intraday entitlement or one spelling is now required."""
        require_credentials(request)
        return (await request.app.state.probe.probe()).as_dict()

    @ingest.get("/interval")
    async def interval(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        found = await request.app.state.probe.stored()
        return {"interval": found or "", "discovered": bool(found)}

    @ingest.post("/historical")
    async def start_historical(request: Request, interval: str = "auto",
                               user: str = Depends(current_user)) -> dict[str, Any]:
        require_credentials(request)
        chosen = _interval(interval)
        if not request.app.state.ingest.start(chosen):
            raise AppError(409, "A download is already running. Watch its progress rather than starting a second "
                                "one.", code="already_running")
        return {"started": True, "interval": chosen}

    @ingest.get("/progress")
    async def historical_progress(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        return request.app.state.ingest.equity.progress.as_dict()

    @ingest.get("/coverage")
    async def historical_coverage(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Approximate rows from information_schema (counting 2,000 tables would be far slower and an
        estimate is enough for a coverage indicator)."""
        db = request.app.state.db
        summary = await _db(db.query, "SELECT COUNT(*) AS tables_present, COALESCE(SUM(table_rows), 0) AS approx_rows "
                                      "FROM information_schema.tables WHERE table_schema = DATABASE()")
        companies = await _db(db.query, "SELECT COUNT(*) AS n FROM company")
        return {"companies": int(companies[0]["n"]), "tablesPresent": int(summary[0]["tables_present"]),
                "approxBars": int(summary[0]["approx_rows"])}

    # ------------------------------------------------------------------ macro

    @macro.post("/refresh")
    async def macro_refresh(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Resolve today's instrument set into the registry without downloading."""
        try:
            registry = await request.app.state.ingest.refresh_registry()
        except DatabaseUnavailable as error:
            raise AppError(503, f"Market database unavailable: {error}", code="database_unavailable") from error
        except RuntimeError as error:
            raise AppError(502, str(error)) from error
        return {"count": len(registry), "instruments": _jsonable(registry)}

    @macro.get("/instruments")
    async def macro_instruments(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        registry = await _db(request.app.state.store.registry)
        return {"count": len(registry), "instruments": _jsonable(registry)}

    @macro.get("/probe")
    async def macro_probe(request: Request, exchange: str = Query(...), scrip: str = Query(...),
                          interval: str = Query("auto"), user: str = Depends(current_user)) -> dict[str, Any]:
        """Fetch ONE instrument and report what came back (bars, first/last, API message)."""
        creds = require_credentials(request)
        ex = exchange.strip().upper()
        if not _EXCHANGE.match(ex) or not _SCRIP.match(scrip.strip()):
            raise AppError(400, "Exchange must be two letters (NC, BC, RN, NF, MX) and scrip a number.")
        chosen = _interval(interval)
        if chosen.lower() == "auto":
            chosen = await request.app.state.probe.stored() or ""
            if not chosen:
                raise AppError(409, "No minute interval has been established yet. Run the stock download or "
                                    "'Probe interval' first.")
        payload = await request.app.state.sharekhan.historical(ex, scrip.strip(), chosen, creds)
        found = sample(payload)
        out: dict[str, Any] = {"exchange": ex, "scrip": scrip.strip(), "interval": chosen, "bars": found.bars,
                               "intraday": found.intraday, "first": found.first, "last": found.last,
                               "apiMessage": str(payload.get("message", "")) if isinstance(payload, dict) else ""}
        if found.bars == 0:
            try:
                parse_bars(payload)
            except BarParseError as error:
                out["note"] = str(error)
        return out

    @macro.post("/download")
    async def macro_download(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        require_credentials(request)
        if not await request.app.state.probe.stored():
            raise AppError(409, "No minute interval has been established yet. Run the stock download first, "
                                "which discovers and stores it.", code="no_interval")
        if not request.app.state.ingest.start_macro():
            raise AppError(409, "A macro download is already running.", code="already_running")
        return {"started": True}

    @macro.get("/progress")
    async def macro_progress(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        return request.app.state.ingest.macro.progress.as_dict()

    # --------------------------------------------------------------- universe

    async def _scan(request: Request):
        state = request.app.state
        try:
            rows = await state.instruments.rows("NC", refresh=True)     # live: listings change weekly
        except AppError:
            raise
        held = await asyncio.to_thread(state.universe.held_symbols)
        return scan(rows, held)

    @universe.post("/scan")
    async def universe_scan(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Classify the NSE master and report what would be added and why the rest was excluded.
        Writes nothing."""
        report, _ = await _scan(request)
        return report

    @universe.post("/add")
    async def universe_add(request: Request, limit: int = Query(0, ge=0, le=5000),
                           user: str = Depends(current_user)) -> dict[str, Any]:
        """Rescans server-side and inserts the candidates. Never accepts symbols from the client: the
        classification rules are the only thing allowed to decide what enters the universe."""
        _, candidates = await _scan(request)
        return await _db(request.app.state.universe.add, candidates, limit)

    @universe.get("/coverage")
    async def universe_coverage(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        return await _db(request.app.state.universe.coverage)

    @universe.post("/remove-empty")
    async def universe_remove_empty(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Drops companies whose price table has no rows. Irreversible: a removed symbol is a fresh
        candidate again on the next scan."""
        return await _db(request.app.state.universe.remove_empty)

    # ---------------------------------------------------------------- session

    @session.get("/status")
    async def session_status(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        state = request.app.state
        buffered = await asyncio.to_thread(state.store.count_live_bars)
        return {"clock": state.clock.describe(),
                "dataSource": "live" if state.clock.use_live_data() else "Stock_market_new_data",
                "buffer": {"bars": buffered, **state.recorder.status()},
                "reconciliation": state.reconciler.status()}

    @session.get("/watch")
    async def get_watch(request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        rec = request.app.state.recorder
        return {"recording": rec.symbols(), "unresolved": rec.unresolved}

    @session.post("/watch")
    async def set_watch(body: WatchBody, request: Request, user: str = Depends(current_user)) -> dict[str, Any]:
        """Choose the symbols recorded all day (live bars are persisted, so a restart keeps the
        morning). Replaces the list."""
        cleaned = []
        for raw in body.symbols:
            if not _SYMBOL.match((raw or "").strip()):
                raise AppError(400, f"Not a valid symbol: {str(raw)[:40]!r}")
            cleaned.append(raw.strip())
        try:
            return await request.app.state.recorder.set_symbols(cleaned)
        except ValueError as error:
            raise AppError(400, str(error)) from error
        except DatabaseUnavailable as error:
            raise AppError(503, f"Market database unavailable: {error}", code="database_unavailable") from error

    @session.post("/consolidate")
    async def consolidate(request: Request, day: str | None = Query(None, alias="date"),
                          user: str = Depends(current_user)) -> dict[str, Any]:
        """Run the end-of-day reconciliation by hand (the 18:00 run can fail, and the token dies at
        midnight). Defaults to today; an earlier day works while Sharekhan still serves it."""
        try:
            target = date.fromisoformat(day) if day else request.app.state.clock.now().date()
        except ValueError:
            raise AppError(400, "date must look like 2026-09-21.") from None
        if target > request.app.state.clock.now().date():
            raise AppError(400, "That date is in the future.")
        return await request.app.state.reconciler.run_and_write(target)

    return [ingest, macro, universe, session]


def _jsonable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dates from MySQL -> ISO text (FastAPI would do it, but the registry rows are shown as-is)."""
    return [{k: (v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in r.items()} for r in rows]
