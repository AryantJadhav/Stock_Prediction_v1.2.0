"""Stand-ins for the database store and the broker, shared by the step-5 tests.

FakeStore keeps the one behaviour the real store gets from MySQL: INSERT IGNORE against
UNIQUE(date), so a repeated bar is not counted as new.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Callable

import httpx

from app.broker.client import Credentials, SharekhanClient
from app.db import DatabaseUnavailable
from app.market.history import table_for


class FakeStore:
    def __init__(self):
        self.tables: dict[str, dict[datetime, Any]] = {}
        self.owners: dict[str, set] = {}
        self.expiries: dict[str, set] = {}
        self.settings: dict[str, str] = {}
        self.registry_rows: list[dict[str, Any]] = []
        self.live: dict[tuple[str, datetime], tuple] = {}
        self.down = False
        self.live_writes = 0

    def _check(self):
        if self.down:
            raise DatabaseUnavailable("Market database unreachable: test")

    # bars
    def ensure_equity_table(self, symbol):
        self._check()
        table = table_for(symbol)
        self.tables.setdefault(table, {})
        return table

    def ensure_macro_table(self, table):
        self._check()
        self.tables.setdefault(table, {})
        return table

    def insert_bars(self, table, bars, *, owner_column, owner_id, contract_expiry=None):
        self._check()
        target = self.tables.setdefault(table, {})
        new = 0
        for bar in bars:
            if bar.time not in target:          # INSERT IGNORE against UNIQUE(date)
                target[bar.time] = bar
                new += 1
        self.owners.setdefault(table, set()).add((owner_column, owner_id))
        self.expiries.setdefault(table, set()).add(contract_expiry)
        return new

    # settings
    def stored_interval(self):
        self._check()
        return self.settings.get("interval")

    def remember_interval(self, interval):
        self._check()
        self.settings["interval"] = interval

    # registry
    def sync_registry(self, instruments):
        self._check()
        for i in instruments:
            self.ensure_macro_table(i["table"])
            existing = next((r for r in self.registry_rows if (r["category"], r["symbol"]) == (i["category"], i["symbol"])), None)
            entry = {"symbol": i["symbol"], "category": i["category"], "exchange": i["exchange"],
                     "scrip_code": i["scripCode"], "expiry": i["expiry"], "table_name": i["table"]}
            if existing:
                existing.update(entry)
            else:
                self.registry_rows.append({"instrument_id": len(self.registry_rows) + 1, **entry})
        return self.registry()

    def registry(self):
        return sorted(self.registry_rows, key=lambda r: (r["category"], r["symbol"]))

    # live buffer
    def write_live_bars(self, rows):
        self._check()
        self.live_writes += 1
        for row in rows:
            self.live[(row[0], row[1])] = row

    def live_bars(self, symbol, day):
        self._check()
        out = [{"bar_time": r[1], "open": r[2], "high": r[3], "low": r[4], "close": r[5], "volume": r[6],
                "tick_count": r[7]} for (s, t), r in sorted(self.live.items()) if s == symbol.upper() and t.date() == day]
        return out

    def live_symbols(self, day):
        self._check()
        return sorted({s for (s, t) in self.live if t.date() == day})

    def count_live_bars(self):
        return len(self.live)

    def clear_live_bars_for_day(self, symbols, day):
        self._check()
        gone = [k for k in self.live if k[0] in {s.upper() for s in symbols} and k[1].date() == day]
        for k in gone:
            del self.live[k]
        return len(gone)


def bar_rows(day: str, times: list[str], base: float = 100.0):
    """Sharekhan-shaped rows: day-first unpadded date, separate time, `qty` volume."""
    return [{"tradeDate": day, "tradeTime": t, "open": base, "high": base + 1, "low": base - 1,
             "close": base + i * 0.1, "qty": 100 + i} for i, t in enumerate(times)]


class Broker:
    """A Sharekhan API stand-in. `responses[(exchange, scrip, interval)]` is a payload, None for an
    empty body, or an int status. Records every call."""

    def __init__(self, responses: dict[tuple[str, str, str], Any] | None = None,
                 default: Callable[[str, str, str], Any] | None = None):
        self.responses = responses or {}
        self.default = default
        self.calls: list[tuple[str, str, str]] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            parts = request.url.path.strip("/").split("/")
            assert parts[:3] == ["skapi", "services", "historical"], request.url
            key = (parts[3], parts[4], parts[5])
            self.calls.append(key)
            found = self.responses.get(key)
            if found is None and key not in self.responses and self.default:
                found = self.default(*key)
            if isinstance(found, int):
                if found == 302:
                    return httpx.Response(302, headers={"location": "https://api.sharekhan.com/login"})
                return httpx.Response(found, json={"message": "Invalid Chart Period", "error_type": "bad_request"})
            if found is None:
                return httpx.Response(200, content=b"")
            return httpx.Response(200, content=json.dumps(found).encode())
        return httpx.MockTransport(handler)

    def client(self) -> tuple[SharekhanClient, httpx.AsyncClient]:
        http = httpx.AsyncClient(transport=self.transport())
        return SharekhanClient(http), http


CREDS = Credentials("KEY", "TOKEN")


def creds() -> Credentials:
    return CREDS
