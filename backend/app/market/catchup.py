"""Fills in today's candles from Sharekhan's own trailing intraday window.

Live ticks alone can never produce a complete "today" chart: they only cover the
time since THIS PROCESS started watching a symbol, and Sharekhan does not serve
today's minute bars through the historical API until after the close -- except
that its historical endpoint's "trailing window" of intraday data (documented
elsewhere as roughly 7-10 sessions) already INCLUDES today up to now, since it is
a rolling window, not a fixed set of past days. So instead of requiring the app
to have run gaplessly since the 09:15 open, the first subscriber to a symbol each
day borrows today's bars from that same call -- and this still helps a process
that has been running (and building SOME of today from ticks) for hours already:
whatever it is missing is only ever the stretch before it started, which is
exactly what `CandleBuilder.preload` merges in, in front of whatever exists.
Live ticks always win: preload can only ever add candles strictly earlier than
the earliest one already tracked.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from typing import Callable

from ..broker.client import SharekhanClient
from ..broker.session import BrokerSession
from ..ingest.bars import parse_bars, plausible
from ..ingest.store import MarketStore
from .candles import Candle, CandleBuilder
from .timeframes import SESSION_OPEN, now_ist

log = logging.getLogger(__name__)


class TodayCatchup:
    def __init__(self, *, client: SharekhanClient, session: BrokerSession, store: MarketStore,
                 builder: CandleBuilder, now: Callable[[], datetime] = now_ist):
        self._client, self._session, self._store, self._builder = client, session, store, builder
        self._now = now
        self._tried: dict[str, date] = {}   # feed key -> the day it was last attempted (success or not)

    def _earliest_today(self, key: str, today: date):
        times = [c.time for c in self._builder.minute_candles(key) if c.time.date() == today]
        return min(times) if times else None

    async def ensure(self, key: str, exchange: str, scrip: str) -> None:
        """Best-effort; never raises. Called on subscribe, before the snapshot is built, so a
        successful fetch is already reflected in what the client is about to be sent."""
        today = self._now().date()
        if self._tried.get(key) == today:
            return                                  # already tried today (worked, failed, or found no gap)

        earliest = self._earliest_today(key, today)
        if earliest is not None and earliest.time() <= SESSION_OPEN:
            self._tried[key] = today
            return                                  # already covers the open: no gap exists, skip the call

        creds = self._session.credentials()
        if creds is None or not creds.access_token:
            return                                  # no live broker session yet: try again next subscribe
        interval = await asyncio.to_thread(self._store.stored_interval)
        if not interval:
            return                                  # not discovered yet -- run the historical download once
        self._tried[key] = today

        try:
            payload = await self._client.historical(exchange, scrip, interval, creds)
            bars = parse_bars(payload)
        except Exception as error:  # noqa: BLE001 - a failed catch-up must never block the subscribe
            log.info("today catch-up for %s: %s", key, error)
            return

        checked = plausible(bars, self._now())
        todays = [b for b in checked.kept if b.time.date() == today]
        if not todays:
            span = f"{min(b.time for b in bars)} .. {max(b.time for b in bars)}" if bars else "no bars at all"
            log.info("today catch-up for %s: %d bars back (%s), none dated %s -- nothing to fill in",
                     key, len(bars), span, today)
            return
        candles = [Candle(b.time, b.open, b.high, b.low, b.close, float(b.volume), 1) for b in todays]
        added = self._builder.preload(key, candles)
        log.info("today catch-up for %s: %d bars for %s, earliest %s, merged=%s (already had from %s)",
                 key, len(todays), today, min(b.time for b in todays).time(), added, earliest)
