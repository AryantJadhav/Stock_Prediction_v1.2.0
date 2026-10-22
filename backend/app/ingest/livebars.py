"""Always-on recording of chosen symbols: live 1-minute bars persisted to
`live_bars_today`, so a restart does not lose the morning.

Sharekhan does not serve today's bars until after the close, so candles built from
live ticks are the ONLY copy of the session until then. They are kept in memory
by the CandleBuilder and mirrored to MySQL here every few seconds; on start the
day's rows are loaded back into the builder.

The buffer is a WITNESS, never the record: after the close the official bars are
fetched and stored, and the buffer is only compared against them (reconcile.py).
`tick_count` is stored per bar because a bar built from three ticks is a far weaker
observation than one built from three hundred.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from typing import Any, Callable

from ..db import DatabaseUnavailable
from ..market.candles import Candle
from .store import MarketStore

log = logging.getLogger(__name__)

OWNER = "recorder"
FLUSH_S = 5.0
MAX_PENDING = 200_000          # a database that stays down must not grow memory without bound
MAX_SYMBOLS = 502              # the 502 stocks the models use; one broker key carries 1000 subscriptions
_WATCHLIST = ("CREATE TABLE IF NOT EXISTS live_watchlist ("
              "symbol VARCHAR(32) PRIMARY KEY, added_at DATETIME) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")


class LiveBarRecorder:
    def __init__(self, *, feed, builder, resolver, store: MarketStore, db, now: Callable[[], datetime],
                 flush_seconds: float = FLUSH_S):
        self._feed, self._builder, self._resolver, self._store, self._db = feed, builder, resolver, store, db
        self._now, self._flush_s = now, flush_seconds
        self._by_key: dict[str, str] = {}          # feed key -> symbol
        self._pending: dict[tuple[str, datetime], tuple] = {}
        self._written_rows: dict[tuple[str, datetime], tuple] = {}   # last version stored, to skip no-op rewrites
        self._written_day: date | None = None
        self._task: asyncio.Task[None] | None = None
        self._loaded = False
        self.written = 0
        self.dropped = 0
        self.last_error: str | None = None
        self.unresolved: list[str] = []
        builder.set_on_close(self.on_close)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="live-bar-recorder")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # The half-built minute is the one most worth saving on shutdown.
        await self.flush(include_forming=True)

    async def _run(self) -> None:
        while True:
            try:
                if not self._loaded:
                    await self._load_saved()
                await self.flush(include_forming=True)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - the recorder must outlive any one bad flush
                self.last_error = str(error)
                log.warning("live bar recorder: %s", error)
            await asyncio.sleep(self._flush_s)

    # ----------------------------------------------------------------- symbol set

    def symbols(self) -> list[str]:
        return sorted(self._by_key.values())

    async def set_symbols(self, symbols: list[str], *, persist: bool = True) -> dict[str, Any]:
        """Replace the recorded set: resolve to feed keys, restore today's saved bars, and hold the
        subscription as one lease among several (the screens' leases are independent of it)."""
        wanted: list[str] = []
        for raw in symbols:
            s = (raw or "").strip().upper()
            if s and s not in wanted:
                wanted.append(s)
        if len(wanted) > MAX_SYMBOLS:
            raise ValueError(f"At most {MAX_SYMBOLS} symbols can be recorded (one broker key carries 1000 "
                             "subscriptions and the screens need some).")
        keys: dict[str, str] = {}
        missing: list[str] = []
        for symbol in wanted:
            key = await self._resolver.key_for(symbol, "NC")
            if key:
                keys[key] = symbol
            else:
                missing.append(symbol)
        self._by_key = keys
        self.unresolved = missing
        self._feed.watch(OWNER, list(keys))
        await self._restore(keys)
        if persist:
            await asyncio.to_thread(self._save_watchlist, sorted(keys.values()))
        return {"recording": sorted(keys.values()), "unresolved": missing}

    async def add_symbol(self, symbol: str) -> None:
        """Add one symbol to the recorded set without disturbing the rest of it. Called automatically
        whenever a chart subscribes (`market/hub.py`), so simply looking at a stock is enough to make
        its intraday history durable across a restart -- no separate visit to the Data page needed.
        A symbol already recorded costs nothing beyond the membership check below."""
        clean = (symbol or "").strip().upper()
        if not clean or clean in self._by_key.values():
            return
        if len(self._by_key) >= MAX_SYMBOLS:
            return                                   # silently capped; the explicit list can still be curated
        key = await self._resolver.key_for(clean, "NC")
        if not key:
            return
        self._by_key[key] = clean
        self._feed.watch(OWNER, list(self._by_key))
        await self._restore({key: clean})
        try:
            await asyncio.to_thread(self._save_watchlist, sorted(self._by_key.values()))
        except DatabaseUnavailable as error:
            # Recording is a bonus on top of a chart subscription: a down database must never stop the chart.
            self.last_error = f"could not save the recorded symbols: {error}"

    def _save_watchlist(self, symbols: list[str]) -> None:
        self._db.execute(_WATCHLIST)
        self._db.execute("DELETE FROM live_watchlist")
        for symbol in symbols:
            self._db.execute("INSERT INTO live_watchlist (symbol, added_at) VALUES (%s, NOW())", (symbol,))

    async def _load_saved(self) -> None:
        """After a restart: the previously chosen symbols come back by themselves."""
        try:
            def read() -> list[str]:
                self._db.execute(_WATCHLIST)
                return [r["symbol"] for r in self._db.query("SELECT symbol FROM live_watchlist ORDER BY symbol")]
            saved = await asyncio.to_thread(read)
        except DatabaseUnavailable as error:
            self.last_error = f"could not load the recorded symbols yet: {error}"
            return                                   # retried on the next tick; the app is up regardless
        self._loaded = True
        if saved and not self._by_key:
            await self.set_symbols(saved, persist=False)

    async def _restore(self, keys: dict[str, str]) -> None:
        today = self._now().date()
        for key, symbol in keys.items():
            if self._builder.minute_candles(key):
                continue                              # live data already there beats anything saved
            try:
                rows = await asyncio.to_thread(self._store.live_bars, symbol, today)
            except DatabaseUnavailable as error:
                self.last_error = f"could not restore today's bars: {error}"
                return
            self._builder.preload(key, [Candle(r["bar_time"], float(r["open"]), float(r["high"]),
                                               float(r["low"]), float(r["close"]), float(r["volume"] or 0),
                                               int(r["tick_count"] or 0)) for r in rows])

    # --------------------------------------------------------------------- input

    def on_close(self, key: str, candle: Candle) -> None:
        """Builder callback (on the tick path: must be cheap and never raise)."""
        symbol = self._by_key.get(key)
        if symbol:
            self._queue(symbol, candle)

    def _queue(self, symbol: str, c: Candle) -> None:
        if len(self._pending) >= MAX_PENDING and (symbol, c.time) not in self._pending:
            self.dropped += 1
            return
        row = (symbol, c.time, c.open, c.high, c.low, c.close, int(round(c.volume)), c.ticks)
        if self._written_rows.get((symbol, c.time)) == row:
            return                                    # the last bar of a finished day would rewrite for ever
        self._pending[(symbol, c.time)] = row

    async def flush(self, include_forming: bool = False) -> int:
        """Write everything pending (and the bars still forming). Returns rows written."""
        today = self._now().date()
        if self._written_day != today:
            self._written_rows.clear()
            self._written_day = today
        if include_forming:
            for key, symbol in list(self._by_key.items()):
                forming = self._builder.forming(key, "1m")
                if forming is not None:
                    self._queue(symbol, forming)
        if not self._pending:
            return 0
        batch = list(self._pending.values())
        try:
            await asyncio.to_thread(self._store.write_live_bars, batch)
        except DatabaseUnavailable as error:
            self.last_error = str(error)              # rows stay queued; the next flush retries
            return 0
        for row in batch:                             # remove only what was written: newer versions stay
            if self._pending.get((row[0], row[1])) is row:
                del self._pending[(row[0], row[1])]
            self._written_rows[(row[0], row[1])] = row
        self.written += len(batch)
        self.last_error = None
        return len(batch)

    def status(self) -> dict[str, Any]:
        return {"recording": self.symbols(), "unresolved": self.unresolved, "pendingBars": len(self._pending),
                "barsWritten": self.written, "barsDropped": self.dropped, "lastError": self.last_error,
                "running": self._task is not None}
