"""Which commodity, currency and index instruments to track, and which contract.

MCX and currency instruments are FUTURES: "CRUDEOIL" is not one instrument but a
new monthly contract each time the last one expires, each with its own scrip code.
A code stored permanently would stop returning data within weeks, so the contract
is re-selected from the live master on every run. Indices are the opposite: one
permanent scrip code, no expiry. They live in the `instrument` registry, not in
`company`, because they are not companies and carry no sector or market cap.

All field names below were read from real master dumps, not guessed.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from .store import macro_table_for

# Exact trading symbol, never a prefix: the master holds both "CRUDEOIL" (lot 100)
# and "CRUDEOILM" (the mini, lot 10) -- a different, thinner market.
COMMODITIES = ("CRUDEOIL", "GOLD", "SILVER", "NATURALGAS")

# GBPINR and EURINR were removed from the old list: both returned an empty body on
# every attempt (thin NSE contracts with no trades in the window), so each cost a
# request per run for a symbol that was never going to contribute data.
CURRENCIES = ("USDINR", "JPYINR")

MCX_FUTURE = "FS"           # MCX future ("OS" is an option)
CURRENCY_FUTURE = "FUTCUR"  # ("OPTCUR" is an option)

# A contract's final days are thin: prices are erratic and some sessions have no
# trades at all (observed: the GOLD contract expiring 05/08 returned nothing for
# 03/08 while CRUDEOIL expiring 19/08 returned a full set for the same day).
ROLL_BUFFER_DAYS = 3


def _text(row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text == "null" else text


def _expiry(row: dict[str, Any]) -> date | None:
    raw = _text(row, "expiry")
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%d/%m/%Y").date()      # day-first, not zero-padded
    except ValueError:
        return None


def _is_future(row: dict[str, Any]) -> bool:
    try:
        strike = float(row.get("strike") or 0)
    except (TypeError, ValueError):
        strike = 0.0
    # Futures carry no strike; options in these segments do and would otherwise look
    # like a valid contract.
    return strike == 0 and str(row.get("optionType", "")).upper() == "FUT"


def near_month(rows: list[dict[str, Any]], exchange: str, future_type: str, wanted: tuple[str, ...],
               category: str, today: date) -> list[dict[str, Any]]:
    """The liquid contract for each wanted symbol.

    Rule 1: skip anything expiring within ROLL_BUFFER_DAYS.
    Rule 2: among the rest take the LAST expiry in the EARLIEST month that has one --
    not simply the nearest expiry. NSE currency lists WEEKLY futures next to the
    monthlies (USDINR: 07/08, 14/08, 21/08, then the August monthly); the weeklies
    barely trade, and picking the nearest chose one and got an empty body. MCX has
    one contract per month, where rule 2 is a no-op and rule 1 does the work.
    """
    earliest = today + timedelta(days=ROLL_BUFFER_DAYS)
    by_month: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    for row in rows:
        symbol = _text(row, "tradingSymbol")
        if not symbol or symbol not in wanted or _text(row, "instType") != future_type or not _is_future(row):
            continue
        expiry = _expiry(row)
        code = _text(row, "scripCode")
        if expiry is None or expiry < earliest or not code:
            continue
        candidate = {"symbol": symbol, "category": category, "exchange": exchange, "instType": future_type,
                     "groupName": _text(row, "groupName"), "scripCode": code, "expiry": expiry,
                     "table": macro_table_for(category, symbol)}
        months = by_month.setdefault(symbol, {})
        month = (expiry.year, expiry.month)
        held = months.get(month)
        if held is None or expiry > held["expiry"]:
            months[month] = candidate
    return [min(months.values(), key=lambda c: c["expiry"]) for months in by_month.values()]


def indices(rows: list[dict[str, Any]], exchange: str) -> list[dict[str, Any]]:
    """Every index on a cash segment, identified by groupName ("Broad Market Indices",
    "Sectoral Indices", ...). India VIX sits under "Strategy Indices" and needs no special case."""
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        group = _text(row, "groupName")
        symbol = _text(row, "tradingSymbol")
        code = _text(row, "scripCode")
        if not group or not group.lower().endswith("indices") or not symbol or not code:
            continue
        found.setdefault(symbol, {"symbol": symbol, "category": "INDEX", "exchange": exchange,
                                  "instType": _text(row, "instType"), "groupName": group, "scripCode": code,
                                  "expiry": None, "table": macro_table_for("INDEX", symbol)})
    return list(found.values())


def discover(masters: dict[str, list[dict[str, Any]]], today: date) -> list[dict[str, Any]]:
    """The current instrument set from the live masters (MX, RN, NC, BC)."""
    out: list[dict[str, Any]] = []
    out += near_month(masters.get("MX", []), "MX", MCX_FUTURE, COMMODITIES, "COMMODITY", today)
    out += near_month(masters.get("RN", []), "RN", CURRENCY_FUTURE, CURRENCIES, "CURRENCY", today)
    out += indices(masters.get("NC", []), "NC")
    out += indices(masters.get("BC", []), "BC")
    return out
