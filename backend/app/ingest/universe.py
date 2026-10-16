"""Expanding the tradable universe from the NSE instrument master.

The `EQ` series is not what its name suggests: next to common stock it carries
ETFs, mutual-fund units, sovereign gold bonds, government securities and REITs,
none distinguishable by instType alone. Taking the raw EQ list as "stocks" would
put liquid-fund NAVs and gold-bond prices into an equity model.

Reads the master live rather than a saved dump: listings change weekly, and a
stale file quietly reintroduces delisted names.

Classification rules (each one earned by a real misclassification):
* The ISIN prefix is authoritative because the depository assigns it: INE =
  operating company, INF = fund/ETF unit, IN00 / IN9 = government security.
* Name markers apply only where the ISIN cannot decide, and are WORD-bounded.
  "AMC" is deliberately not a marker (HDFCAMC and ABSLAMC are listed asset
  managers), and "BEES" inside "BRAINBEES" is not an ETF (FIRSTCRY was lost to it).
* SME (SM, ST) and trade-for-trade (BE, BZ) series are excluded: different market
  microstructure, and delivery-only instruments cannot be squared off intraday.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..market.history import table_for
from .store import MarketStore

_EQUITY_ISIN = re.compile(r"^INE", re.I)
_FUND_ISIN = re.compile(r"^INF", re.I)
_GOVERNMENT_ISIN = re.compile(r"^IN(00|9)", re.I)

_FUND_MARKERS = ("ETF", "BEES", "MUTUAL FUND", "INDEX FUND", "LIQUID", "GILT", "FOF", "BHARAT BOND")
_GOVERNMENT_MARKERS = ("GOLDBONDS", "GOLD BONDS", "SGB", "GOI LOAN", "GOVT STOCK")
_FUND_NAME = re.compile(r"\b(?:" + "|".join(re.escape(m) for m in _FUND_MARKERS) + r")\b")

EXCLUDED_TYPES = frozenset({"GB", "SM", "ST", "BE", "BZ", "GS", "MF"})
SAMPLE_SIZE = 15
MAX_FAILURES = 25


@dataclass(frozen=True)
class Candidate:
    symbol: str
    company_name: str | None
    isin: str | None
    scrip_code: str | None
    industry: str | None

    def as_dict(self) -> dict[str, Any]:
        return {"symbol": self.symbol, "companyName": self.company_name, "isin": self.isin,
                "scripCode": self.scrip_code, "industry": self.industry}


def _text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text == "null" else text


def classify(row: dict[str, Any]) -> tuple[bool, str]:
    """(keep, reason)."""
    inst = _text(row, "instType").upper()
    name = _text(row, "companyName").upper()
    symbol = _text(row, "tradingSymbol").upper()
    isin = _text(row, "isinCode").upper()
    group = _text(row, "groupName")

    if not symbol:
        return False, "no_trading_symbol"
    if inst in EXCLUDED_TYPES:
        return False, f"instType={inst}"
    if inst != "EQ":
        return False, f"instType={inst or 'blank'}"
    if group.lower().endswith("indices"):
        return False, "index"
    # The ISIN decides, and no name rule may override it.
    if _EQUITY_ISIN.match(isin):
        return True, "equity"
    if _GOVERNMENT_ISIN.match(isin):
        return False, "government_security_isin"
    if _FUND_ISIN.match(isin):
        return False, "fund_isin"
    if any(m in name or m in symbol for m in _GOVERNMENT_MARKERS):
        return False, "government_security_name"
    if _FUND_NAME.search(name):
        return False, "fund_name"
    return False, f"undecidable_isin={isin or 'missing'}"


def scan(rows: list[dict[str, Any]], held: set[str]) -> tuple[dict[str, Any], list[Candidate]]:
    """Classify a whole master. Writes nothing. `held` = upper-case symbols already in `company`.
    Returns (report, candidates)."""
    reasons: dict[str, int] = {}
    candidates: list[Candidate] = []
    seen: set[str] = set()

    def count(reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1

    for row in rows:
        keep, reason = classify(row)
        if not keep:
            count(reason)
            continue
        symbol = _text(row, "tradingSymbol").upper()
        if symbol in seen:
            count("duplicate_symbol")
            continue
        seen.add(symbol)
        if symbol in held:
            count("already_held")
            continue
        industry = _text(row, "industry")
        candidates.append(Candidate(symbol, _text(row, "companyName") or None, _text(row, "isinCode") or None,
                                    _text(row, "scripCode") or None,
                                    None if not industry or industry == "NA" else industry))
    report = {"instruments": len(rows), "candidates": len(candidates), "alreadyHeld": len(held),
              "excludedByReason": dict(sorted(reasons.items())),
              "missingIndustry": sum(1 for c in candidates if c.industry is None),
              "sample": [c.as_dict() for c in candidates[:SAMPLE_SIZE]]}
    return report, candidates


_COMPANY_UPSERT = (
    "INSERT INTO company (symbol, company_name, exchange, industry, scrip_code, isin) "
    "VALUES (%s, %s, 'NSE', %s, %s, %s) "
    "ON DUPLICATE KEY UPDATE company_name = COALESCE(VALUES(company_name), company_name), "
    "industry = COALESCE(VALUES(industry), industry), scrip_code = VALUES(scrip_code), "
    "isin = COALESCE(VALUES(isin), isin)")


class Universe:
    def __init__(self, store: MarketStore, db):
        self._store, self._db = store, db

    def held_symbols(self) -> set[str]:
        try:
            return {str(r["symbol"]).upper() for r in self._db.query("SELECT symbol FROM company")}
        except Exception:  # noqa: BLE001 - an empty or missing company table is a valid starting state
            return set()

    def add(self, candidates: list[Candidate], limit: int = 0) -> dict[str, Any]:
        """Insert candidates into `company` and create their price tables.

        sector stays NULL: Sharekhan's master carries `industry` but no sector, and inventing one
        would put a fabricated category into the model's sector embedding.
        """
        batch = candidates[:limit] if 0 < limit < len(candidates) else candidates
        held = self.held_symbols()
        inserted = tables = skipped = 0
        failures: list[str] = []
        for c in batch:
            if c.symbol in held:
                skipped += 1
                continue
            if not table_for(c.symbol):
                # A symbol of only punctuation would map to an empty name and collide with everything else.
                failures.append(f"{c.symbol}: unusable table name")
                continue
            try:
                self._db.execute(_COMPANY_UPSERT, (c.symbol, c.company_name, c.industry, c.scrip_code, c.isin))
                inserted += 1
                self._store.ensure_equity_table(c.symbol)
                tables += 1
            except Exception as error:  # noqa: BLE001
                if len(failures) < MAX_FAILURES:
                    failures.append(f"{c.symbol}: {error}")
        try:
            total = int(self._db.query("SELECT COUNT(*) AS n FROM company")[0]["n"])
        except Exception:  # noqa: BLE001
            total = 0
        return {"requested": len(batch), "inserted": inserted, "tablesCreated": tables,
                "skippedAlreadyHeld": skipped, "failures": failures, "companyTotal": total,
                "note": "Press 'Download historical data'. Sharekhan serves roughly 10 trading days of "
                        "intraday, so new symbols start shallow and deepen with each daily run."}

    def coverage(self) -> dict[str, Any]:
        """Which symbols actually hold bars. table_rows is an InnoDB estimate: good for 'has any
        data', not for exact counts."""
        symbols = [str(r["symbol"]) for r in self._db.query("SELECT symbol FROM company ORDER BY symbol")]
        # Aliased: MySQL 8 reports information_schema columns in UPPER case unless renamed.
        counts = {str(r["tname"]).lower(): int(r["trows"] or 0) for r in self._db.query(
            "SELECT table_name AS tname, table_rows AS trows FROM information_schema.tables "
            "WHERE table_schema = DATABASE()")}
        empty: list[str] = []
        with_data = no_table = 0
        for symbol in symbols:
            rows = counts.get(table_for(symbol))
            if rows is None:
                no_table += 1
            elif rows > 0:
                with_data += 1
            else:
                empty.append(symbol)
        return {"companies": len(symbols), "withData": with_data, "emptyTable": len(empty), "noTable": no_table,
                "emptySample": empty[:40],
                "note": "table_rows is an InnoDB estimate: good for 'has any data', not for exact counts."}

    def remove_empty(self) -> dict[str, Any]:
        """Drop companies whose price table has no rows -- Sharekhan had no trades for them in the
        fetch window (typically a thin or near-expiry contract), so they cannot help the model.

        Irreversible: a removed symbol is a fresh candidate again on the next scan, since only
        `company` rows are checked for "already held".
        """
        symbols = [str(r["symbol"]) for r in self._db.query("SELECT symbol FROM company ORDER BY symbol")]
        counts = {str(r["tname"]).lower(): int(r["trows"] or 0) for r in self._db.query(
            "SELECT table_name AS tname, table_rows AS trows FROM information_schema.tables "
            "WHERE table_schema = DATABASE()")}
        removed: list[str] = []
        tables_dropped = 0
        for symbol in symbols:
            rows = counts.get(table_for(symbol))
            if rows:
                continue                                # has data: never touched
            self._db.execute("DELETE FROM company WHERE symbol = %s", (symbol,))
            removed.append(symbol)
            if rows == 0:                               # 0 means the table exists but is empty; None means no table
                self._db.execute(f"DROP TABLE IF EXISTS `{table_for(symbol)}`")
                tables_dropped += 1
        try:
            total = int(self._db.query("SELECT COUNT(*) AS n FROM company")[0]["n"])
        except Exception:  # noqa: BLE001
            total = 0
        return {"removed": len(removed), "removedSample": removed[:40], "tablesDropped": tables_dropped,
                "companyTotal": total}
