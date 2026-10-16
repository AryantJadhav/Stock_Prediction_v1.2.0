"""Application factory.

Run with:  python -m uvicorn app.main:app --host 127.0.0.1 --port 8081
(or `python -m app` / start.ps1).
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api import auth as auth_api
from .api import broker as broker_api
from .api import health as health_api
from .api import ingest as ingest_api
from .api import live as live_api
from .api import market as market_api
from .api import portfolio as portfolio_api
from .api import prediction as prediction_api
from .api import sharekhan as sharekhan_api
from .auth.clerk import ClerkVerifier
from .auth.sessions import SessionStore
from .broker.client import SharekhanClient
from .broker.feed import LiveFeed
from .broker.feedkeys import FeedKeyResolver
from .broker.instruments import InstrumentMaster
from .broker.session import BrokerSession
from .config import Settings, load_settings
from .db import Database
from .errors import AppError, install_error_handlers
from .ingest.historical import HistoricalIngest
from .ingest.livebars import LiveBarRecorder
from .ingest.probe import IntervalProbe
from .ingest.reconcile import Reconciler
from .ingest.store import MarketStore
from .ingest.universe import Universe
from .market.candles import CandleBuilder
from .market.catchup import TodayCatchup
from .market.clock import MarketClock
from .market.history import HistoryReader
from .market.hub import MarketHub
from .market.service import CandleService
from .market.timeframes import now_ist
from .prediction.client import PredictionClient
from .storage.cipher import CredentialCipher
from .storage.credentials import CredentialStore
from .storage.supabase import SupabaseClient
from .storage.users import UserDirectory

log = logging.getLogger("stockpulse")


class SinglePageFiles(StaticFiles):
    """Static files, plus index.html for app routes.

    The UI uses real URL paths (/login, /holdings, and Clerk's own /login/factor-one steps), so a
    reload or a bookmark asks the server for a path that is not a file. Those get the app shell and
    the browser router takes over. Missing FILES (an asset with an extension) and anything under
    /api or /ws stay honest 404s -- otherwise a broken script URL would "succeed" with HTML.
    """

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as error:
            # Starlette hands over an OS path: backslashes on Windows. Normalise before matching.
            path = path.replace("\\", "/")
            leaf = path.rsplit("/", 1)[-1]
            if error.status_code != 404 or path.startswith(("api/", "ws/")) or "." in leaf:
                raise
            return await super().get_response("index.html", scope)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Everything below is constructed WITHOUT touching the network or the
        # database, so a missing Supabase key, encryption key or MySQL server
        # leaves the app bootable and merely reported as "not configured".
        http = httpx.AsyncClient()
        cipher = CredentialCipher(settings.app_encryption_key)
        supabase = SupabaseClient(settings.supabase_url, settings.supabase_service_key, http)
        db = Database(settings)
        app.state.settings = settings
        app.state.http = http
        app.state.db = db
        app.state.cipher = cipher
        app.state.supabase = supabase
        app.state.credentials = CredentialStore(supabase, cipher)
        app.state.users = UserDirectory(supabase)
        app.state.sessions = SessionStore(settings.session_ttl_hours * 3600)
        app.state.clerk = ClerkVerifier(settings.clerk_issuer, http)

        # One broker session per slot; the secondary only splits subscription load.
        def new_session(name: str) -> BrokerSession:
            return BrokerSession(name, vendor_key=settings.sharekhan_vendor_key,
                                 version_id=settings.sharekhan_version_id, state=settings.sharekhan_state,
                                 customer_id=settings.sharekhan_customer_id if name == "primary" else "")

        app.state.broker, app.state.broker2 = new_session("primary"), new_session("secondary")
        app.state.sharekhan = SharekhanClient(http)
        app.state.instruments = InstrumentMaster(app.state.sharekhan)
        app.state.resolver = FeedKeyResolver(app.state)
        app.state.feed = LiveFeed(app.state.broker, app.state.broker2)

        # Market data: clock -> candle builder -> hub -> screens.
        app.state.clock = MarketClock(now_ist, db)
        app.state.builder = CandleBuilder(now_ist)
        app.state.history = HistoryReader(db)
        app.state.candle_service = CandleService(app.state.builder, app.state.history)
        app.state.hub = MarketHub(feed=app.state.feed, builder=app.state.builder,
                                  service=app.state.candle_service, resolver=app.state.resolver,
                                  clock=app.state.clock, sessions=app.state.sessions)
        app.state.feed.add_listener(app.state.hub.on_tick)

        # Downloads, universe, and the always-on recording of chosen symbols.
        def credentials():
            creds = app.state.broker.credentials()
            if creds is None or not creds.access_token:
                raise AppError(428, "No live Sharekhan session (the token expires at midnight IST).",
                               code="broker_not_connected")
            return creds

        async def scrip_of(symbol: str):
            return (await app.state.instruments.symbols("NC")).get(symbol.upper())

        def company_id_of(symbol: str):
            rows = db.query("SELECT company_id FROM company WHERE UPPER(symbol) = %s LIMIT 1", (symbol.upper(),))
            return int(rows[0]["company_id"]) if rows else None

        store = MarketStore(db)
        app.state.store = store
        # Fills in today's gap before this process started watching a symbol, from Sharekhan's own
        # trailing intraday window -- set on the hub now that the pieces it needs all exist.
        app.state.hub.catchup = TodayCatchup(client=app.state.sharekhan, session=app.state.broker,
                                             store=store, builder=app.state.builder, now=now_ist)
        app.state.probe = IntervalProbe(app.state.sharekhan, store, credentials)
        app.state.ingest = HistoricalIngest(
            client=app.state.sharekhan, store=store, probe=app.state.probe, credentials=credentials,
            masters=app.state.instruments.rows, query=db.query, now=now_ist)
        app.state.universe = Universe(store, db)
        app.state.recorder = LiveBarRecorder(feed=app.state.feed, builder=app.state.builder,
                                             resolver=app.state.resolver, store=store, db=db, now=now_ist)
        # A chart subscription is also enough to make a symbol's intraday history durable across a
        # restart -- no separate visit to the Data page needed.
        app.state.hub.recorder = app.state.recorder
        app.state.reconciler = Reconciler(
            store=store, ingest=app.state.ingest, probe=app.state.probe, clock=app.state.clock, now=now_ist,
            broker_usable=lambda: app.state.broker.usable, scrip_of=scrip_of, company_id_of=company_id_of,
            report_dir=Path(settings.data_dir))

        app.state.feed.start()   # idle until a session is usable and something is watched
        app.state.hub.start()
        app.state.recorder.start()
        app.state.reconciler.start()

        app.state.prediction = PredictionClient(http, settings.prediction_service_url)
        log.info("Ready: supabase=%s encryption=%s", supabase.configured, cipher.configured)
        try:
            yield
        finally:
            await app.state.reconciler.stop()
            await app.state.ingest.equity.stop()
            await app.state.ingest.macro.stop()
            await app.state.recorder.stop()          # flushes the half-built minute
            await app.state.hub.stop()
            await app.state.feed.stop()
            await http.aclose()
            db.close()

    app = FastAPI(title="StockPulse", version="2.0.0", lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    install_error_handlers(app)
    app.include_router(health_api.router)
    app.include_router(auth_api.router)
    app.include_router(broker_api.router)
    for router in sharekhan_api.build_routers():
        app.include_router(router)
    app.include_router(live_api.router)
    app.include_router(market_api.router)
    app.include_router(portfolio_api.router)
    for router in ingest_api.build_routers():
        app.include_router(router)
    app.include_router(prediction_api.router)

    @app.middleware("http")
    async def no_store_for_pages(request: Request, call_next):
        # The pages are read straight off disk and an edit is meant to show on
        # the next reload. A cached login page looks exactly like a change that
        # did not take effect. Local-only app, so this is fine.
        response = await call_next(request)
        if not request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    frontend = Path(settings.frontend_dir)
    if frontend.is_dir():
        # Same origin as the API: Clerk will not initialise on file:// and
        # sessionStorage is per-origin, so login and app must share one.
        app.mount("/", SinglePageFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
