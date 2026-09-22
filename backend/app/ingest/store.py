"""Writes to the market database: per-symbol price tables, the macro registry,
settings and the live-bar buffer.

Every write is idempotent. Each price table has UNIQUE KEY (date) and inserts use
INSERT IGNORE, so the database itself does the gap filling: bars already present
are skipped, missing ones land, and re-running never duplicates or overwrites.

All methods are blocking (PyMySQL); callers run them with asyncio.to_thread.
Identifiers cannot be parameterised, so every table name is normalised to
[a-z0-9_] before it reaches SQL -- nothing that arrives from a request or from
Sharekhan's master can alter a statement.
"""
from __future__ import annotations

import re
import threading
from datetime import date, datetime
from typing import Any, Iterable

from ..db import Database
from ..market.history import table_for
from .bars import Bar

CHUNK = 500
_UNSAFE = re.compile(r"[^a-z0-9_]")
_SETTING_INTERVAL = "sharekhan.minute.interval"

_EQUITY_TABLE = ("CREATE TABLE IF NOT EXISTS `{t}` ("
                 "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                 "company_id INT NULL,"
                 "date DATETIME NOT NULL,"
                 "open DECIMAL(18,4) NOT NULL,"
                 "high DECIMAL(18,4) NOT NULL,"
                 "low DECIMAL(18,4) NOT NULL,"
                 "close DECIMAL(18,4) NOT NULL,"
                 "volume BIGINT DEFAULT 0,"
                 "UNIQUE KEY uq_bar (date),"
                 "KEY idx_company (company_id)"
                 ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")

# Which contract produced a bar is recorded because futures prices JUMP at a roll:
# the new contract trades at a different level, and that step is not a market move.
_MACRO_TABLE = ("CREATE TABLE IF NOT EXISTS `{t}` ("
                "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
                "instrument_id INT NULL,"
                "date DATETIME NOT NULL,"
                "open DECIMAL(18,4) NOT NULL,"
                "high DECIMAL(18,4) NOT NULL,"
                "low DECIMAL(18,4) NOT NULL,"
                "close DECIMAL(18,4) NOT NULL,"
                "volume BIGINT DEFAULT 0,"
                "contract_expiry DATE NULL,"
                "UNIQUE KEY uq_bar (date),"
                "KEY idx_instrument (instrument_id)"
                ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")

_REGISTRY = ("CREATE TABLE IF NOT EXISTS instrument ("
             "instrument_id INT AUTO_INCREMENT PRIMARY KEY,"
             "symbol VARCHAR(64) NOT NULL,"
             "category VARCHAR(16) NOT NULL,"
             "exchange VARCHAR(4) NOT NULL,"
             "inst_type VARCHAR(16),"
             "group_name VARCHAR(96),"
             "scrip_code VARCHAR(32),"
             "expiry DATE NULL,"
             "table_name VARCHAR(80) NOT NULL,"
             "updated_at DATETIME,"
             "UNIQUE KEY uq_instrument (category, symbol)"
             ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")

_SETTINGS = ("CREATE TABLE IF NOT EXISTS app_settings ("
             "setting_key VARCHAR(64) PRIMARY KEY,"
             "setting_value VARCHAR(255),"
             "updated_at DATETIME"
             ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")

_LIVE_BARS = ("CREATE TABLE IF NOT EXISTS live_bars_today ("
              "symbol VARCHAR(32) NOT NULL,"
              "bar_time DATETIME NOT NULL,"
              "open DECIMAL(18,4) NOT NULL,"
              "high DECIMAL(18,4) NOT NULL,"
              "low DECIMAL(18,4) NOT NULL,"
              "close DECIMAL(18,4) NOT NULL,"
              "volume BIGINT DEFAULT 0,"
              "tick_count INT DEFAULT 0,"
              "written_at DATETIME,"
              "PRIMARY KEY (symbol, bar_time)"
              ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4")

_MACRO_PREFIX = {"COMMODITY": "com_", "CURRENCY": "cur_"}


def macro_table_for(category: str, symbol: str) -> str:
    """Prefixed by category on purpose: "SILVER" is both an MCX commodity and the
    ticker of an NSE ETF, and without the prefix the commodity would overwrite the
    ETF's bars with nothing reporting an error."""
    return _MACRO_PREFIX.get(category, "idx_") + re.sub(r"[^a-z0-9]", "", symbol.lower())


def safe_table(name: str) -> str:
    cleaned = _UNSAFE.sub("", name.lower())[:64]
    if not cleaned:
        raise ValueError(f"unusable table name from {name!r}")
    return cleaned


class MarketStore:
    def __init__(self, db: Database):
        self._db = db
        self._prepared: set[str] = set()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ tables

    def _prepare(self, table: str, ddl: str, patch: str | None = None) -> None:
        with self._lock:
            if table in self._prepared:
                return
        self._db.execute(ddl.format(t=table))
        if patch:
            # Tables provisioned before company_id existed: CREATE IF NOT EXISTS will
            # not add it and MySQL has no ADD COLUMN IF NOT EXISTS, so check and patch.
            present = self._db.query(
                "SELECT COUNT(*) AS n FROM information_schema.columns "
                "WHERE table_schema = DATABASE() AND table_name = %s AND column_name = %s",
                (table, patch))
            if not present or not present[0]["n"]:
                self._db.execute(f"ALTER TABLE `{table}` ADD COLUMN company_id INT NULL AFTER id, "
                                 "ADD KEY idx_company (company_id)")
        with self._lock:
            self._prepared.add(table)              # only after success: a failure is retried

    def ensure_equity_table(self, symbol: str) -> str:
        table = table_for(symbol)
        if not table:
            raise ValueError(f"unusable table name for symbol {symbol!r}")
        self._prepare(table, _EQUITY_TABLE, patch="company_id")
        return table

    def ensure_macro_table(self, table: str) -> str:
        table = safe_table(table)
        self._prepare(table, _MACRO_TABLE)
        return table

    # --------------------------------------------------------------- bar writes

    def insert_bars(self, table: str, bars: Iterable[Bar], *, owner_column: str,
                    owner_id: int | None, contract_expiry: date | None = None) -> int:
        """INSERT IGNORE the bars; returns how many were actually new."""
        rows = list(bars)
        if not rows:
            return 0
        macro = owner_column == "instrument_id"
        columns = f"{owner_column}, date, open, high, low, close, volume" + (", contract_expiry" if macro else "")
        marks = "%s, %s, %s, %s, %s, %s, %s" + (", %s" if macro else "")
        sql = f"INSERT IGNORE INTO `{safe_table(table)}` ({columns}) VALUES ({marks})"
        written = 0
        for start in range(0, len(rows), CHUNK):
            batch = []
            for b in rows[start:start + CHUNK]:
                values: tuple[Any, ...] = (owner_id, b.time, b.open, b.high, b.low, b.close, b.volume)
                batch.append(values + (contract_expiry,) if macro else values)
            with self._db.connection() as conn, conn.cursor() as cursor:
                written += max(0, cursor.executemany(sql, batch) or 0)
        return written

    # ---------------------------------------------------------------- settings

    def get_setting(self, key: str) -> str | None:
        self._db.execute(_SETTINGS)
        rows = self._db.query("SELECT setting_value FROM app_settings WHERE setting_key = %s", (key,))
        value = rows[0]["setting_value"] if rows else None
        return value.strip() if isinstance(value, str) and value.strip() else None

    def set_setting(self, key: str, value: str) -> None:
        self._db.execute(_SETTINGS)
        self._db.execute("INSERT INTO app_settings (setting_key, setting_value, updated_at) VALUES (%s, %s, NOW()) "
                         "ON DUPLICATE KEY UPDATE setting_value = VALUES(setting_value), updated_at = VALUES(updated_at)",
                         (key, value))

    def stored_interval(self) -> str | None:
        return self.get_setting(_SETTING_INTERVAL)

    def remember_interval(self, interval: str) -> None:
        self.set_setting(_SETTING_INTERVAL, interval)

    # ---------------------------------------------------------------- registry

    def ensure_registry(self) -> None:
        self._db.execute(_REGISTRY)

    def sync_registry(self, instruments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Upsert the discovered set. scrip_code and expiry are the fields that MOVE:
        each roll gives the same symbol a new contract."""
        self.ensure_registry()
        for i in instruments:
            self._db.execute(
                "INSERT INTO instrument (symbol, category, exchange, inst_type, group_name, scrip_code, expiry, "
                "table_name, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW()) "
                "ON DUPLICATE KEY UPDATE exchange = VALUES(exchange), inst_type = VALUES(inst_type), "
                "group_name = VALUES(group_name), scrip_code = VALUES(scrip_code), expiry = VALUES(expiry), "
                "table_name = VALUES(table_name), updated_at = NOW()",
                (i["symbol"], i["category"], i["exchange"], i.get("instType"), i.get("groupName"),
                 i["scripCode"], i.get("expiry"), i["table"]))
            self.ensure_macro_table(i["table"])
        return self.registry()

    def registry(self) -> list[dict[str, Any]]:
        self.ensure_registry()
        return self._db.query("SELECT instrument_id, symbol, category, exchange, scrip_code, expiry, table_name "
                              "FROM instrument ORDER BY category, symbol")

    # -------------------------------------------------------------- live buffer

    def ensure_live_table(self) -> None:
        self._db.execute(_LIVE_BARS)

    def write_live_bars(self, rows: list[tuple[str, datetime, float, float, float, float, int, int]]) -> None:
        """(symbol, bar_time, o, h, l, c, volume, ticks). A bar already stored is REPLACED by
        the builder's current view of it (the builder holds the whole bar), never added to:
        writing the same bar twice must leave it unchanged."""
        if not rows:
            return
        self.ensure_live_table()
        sql = ("INSERT INTO live_bars_today (symbol, bar_time, open, high, low, close, volume, tick_count, written_at) "
               "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW()) "
               "ON DUPLICATE KEY UPDATE open = VALUES(open), high = VALUES(high), low = VALUES(low), "
               "close = VALUES(close), volume = VALUES(volume), tick_count = VALUES(tick_count), written_at = NOW()")
        with self._db.connection() as conn, conn.cursor() as cursor:
            cursor.executemany(sql, rows)

    def live_bars(self, symbol: str, day: date) -> list[dict[str, Any]]:
        return self._db.query(
            "SELECT bar_time, open, high, low, close, volume, tick_count FROM live_bars_today "
            "WHERE symbol = %s AND bar_time >= %s AND bar_time < %s ORDER BY bar_time",
            (symbol.upper(), datetime.combine(day, datetime.min.time()),
             datetime.combine(date.fromordinal(day.toordinal() + 1), datetime.min.time())))

    def live_symbols(self, day: date) -> list[str]:
        rows = self._db.query(
            "SELECT DISTINCT symbol FROM live_bars_today WHERE bar_time >= %s AND bar_time < %s ORDER BY symbol",
            (datetime.combine(day, datetime.min.time()),
             datetime.combine(date.fromordinal(day.toordinal() + 1), datetime.min.time())))
        return [r["symbol"] for r in rows]

    def count_live_bars(self) -> int:
        try:
            self.ensure_live_table()
            return int(self._db.query("SELECT COUNT(*) AS n FROM live_bars_today")[0]["n"])
        except Exception:  # noqa: BLE001 - a status figure must not raise
            return 0

    def clear_live_bars_for_day(self, symbols: list[str], day: date) -> int:
        """Delete one day's buffered bars for exactly these symbols. Never anything else: the old code
        emptied the whole table, which discarded the only record of any symbol whose official fetch
        had failed, and of any day that had not been reconciled yet."""
        if not symbols:
            return 0
        self.ensure_live_table()
        marks = ", ".join(["%s"] * len(symbols))
        start = datetime.combine(day, datetime.min.time())
        end = datetime.combine(date.fromordinal(day.toordinal() + 1), datetime.min.time())
        return self._db.execute(
            f"DELETE FROM live_bars_today WHERE symbol IN ({marks}) AND bar_time >= %s AND bar_time < %s",
            [s.upper() for s in symbols] + [start, end])
