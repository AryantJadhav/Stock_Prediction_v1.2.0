#!/usr/bin/env python3
"""Filter the NSE instrument master down to operating companies.

The `EQ` series is not what its name suggests. Alongside common stock it carries
ETFs, mutual fund units, sovereign gold bonds, government securities, REITs and
InvITs -- all trading on the same series, all indistinguishable by `instType`.
Treating the raw 2,587 EQ instruments as "stocks" would put liquid-fund NAVs and
gold-bond prices into an equity model.

Every exclusion is written to a second file WITH THE REASON, so the filter can be
audited rather than trusted. A rule that silently drops a real company is worse
than one that lets a fund through: the fund is visible in the output, the
missing company is not.

Reads the dump produced by the Discover-instruments step:
    backend/data/instruments/NC.json

Usage:
    python tools/filter_nse_equities.py
    python tools/filter_nse_equities.py --master backend/data/instruments/NC.json
    python tools/filter_nse_equities.py --exclude-existing        # drop the 519 already held
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

# ── ISIN prefixes ───────────────────────────────────────────────────────────
# The single most reliable signal available, because it is assigned by the
# depository rather than inferred from a name.
#
#   INE...  operating company equity
#   INF...  mutual fund / ETF unit
#   IN00..  government security, sovereign gold bond
#   IN9...  various non-equity instruments
EQUITY_ISIN = re.compile(r"^INE", re.IGNORECASE)
FUND_ISIN = re.compile(r"^INF", re.IGNORECASE)
GOVERNMENT_ISIN = re.compile(r"^IN(00|9)", re.IGNORECASE)

# Name fragments that mark a fund even when the ISIN is missing or unusual.
# Matched against the UPPERCASED company name with word boundaries where the
# fragment could otherwise appear inside a legitimate company name.
#
# "AMC" is deliberately ABSENT. It was here, and it excluded HDFCAMC and
# ABSLAMC -- HDFC Asset Management and Aditya Birla Sun Life AMC, both listed
# operating companies whose business happens to be running funds. The marker was
# meant to catch units ISSUED BY an AMC, which the ISIN test already handles:
# the company is INE..., its fund units are INF.... The name rule was redundant
# and wrong, and only showed up because the exclusions were written out with
# reasons.
FUND_MARKERS = (
    "ETF", "BEES", "MUTUAL FUND", "INDEX FUND",
    "LIQUID", "GILT", "FOF", "BHARAT BOND",
)

# Sovereign gold bonds and government paper by name.
GOVERNMENT_MARKERS = ("GOLDBONDS", "GOLD BONDS", "SGB", "GOI LOAN", "GOVT STOCK")

# instType values that are not common stock.
#   GB  gold bond
#   SM  SME platform -- a separate market with different lot sizes, tick rules
#       and liquidity; mixing it with the main board would put a different
#       microstructure regime into the same model
NON_EQUITY_TYPES = {"GB", "SM"}


def classify(row: dict) -> tuple[bool, str]:
    """Return (keep, reason). Reason explains the decision either way."""
    inst_type = str(row.get("instType") or "").upper()
    name = str(row.get("companyName") or "").upper()
    symbol = str(row.get("tradingSymbol") or "").upper()
    isin = str(row.get("isinCode") or "").upper()
    group = str(row.get("groupName") or "")

    if inst_type in NON_EQUITY_TYPES:
        return False, f"instType={inst_type}"
    if inst_type != "EQ":
        return False, f"instType={inst_type or 'blank'}"
    if group.lower().endswith("indices"):
        return False, "index"

    if not symbol:
        return False, "no_trading_symbol"

    # ISIN decides, and a name rule may not override it.
    #
    # The depository assigns INE to operating companies and INF to fund units.
    # That distinction is authoritative; a company's NAME is not. Checking names
    # first produced two false exclusions: HDFCAMC and ABSLAMC (asset managers,
    # matched on "AMC") and FIRSTCRY (Brainbees Solutions, matched because
    # "BrainBEES" contains the ETF suffix "BEES").
    #
    # Name markers now apply only where the ISIN cannot decide -- missing, or a
    # prefix that means neither company nor fund.
    if EQUITY_ISIN.match(isin):
        return True, "equity"
    if GOVERNMENT_ISIN.match(isin):
        return False, "government_security_isin"
    if FUND_ISIN.match(isin):
        return False, "fund_isin"

    if any(marker in name or marker in symbol for marker in GOVERNMENT_MARKERS):
        return False, "government_security_name"
    # Word-boundary matched, not substring: "BEES" inside "BRAINBEES" is not an
    # ETF, and that is precisely how FIRSTCRY was lost.
    if any(re.search(rf"\b{re.escape(marker)}\b", name) for marker in FUND_MARKERS):
        return False, "fund_name"

    return False, f"undecidable_isin={isin or 'missing'}"


def load_existing(database: str | None) -> set[str]:
    """Symbols already in the company table, so the diff is against reality."""
    if not database:
        return set()
    try:
        import mysql.connector
    except ImportError:
        sys.exit("mysql-connector-python is required for --exclude-existing")
    connection = mysql.connector.connect(
        host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=database,
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=15,
    )
    try:
        cursor = connection.cursor()
        cursor.execute("SELECT UPPER(symbol) FROM company")
        return {str(row[0]) for row in cursor.fetchall()}
    finally:
        connection.close()


def rows_in(payload: dict) -> list[dict]:
    data = payload.get("data")
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    for value in payload.values():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return value
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--master", type=Path,
                        default=Path("backend/data/instruments/NC.json"))
    parser.add_argument("--output", type=Path, default=Path("data/nse_equity_candidates.csv"))
    parser.add_argument("--rejected", type=Path, default=Path("data/nse_excluded.csv"))
    parser.add_argument("--exclude-existing", default="",
                        help="Database whose company table lists symbols already held")
    args = parser.parse_args()

    if not args.master.exists():
        sys.exit(f"{args.master} not found — press 'Discover instruments' first, "
                 "or point --master at the dump")

    payload = json.loads(args.master.read_text(encoding="utf-8"))
    rows = rows_in(payload)
    if not rows:
        sys.exit(f"no instrument array found in {args.master}")
    print(f"instruments in master: {len(rows):,}")

    existing = load_existing(args.exclude_existing or None)
    if existing:
        print(f"already held: {len(existing):,}")

    kept: list[dict] = []
    rejected: list[dict] = []
    reasons = Counter()
    seen: set[str] = set()

    for row in rows:
        keep, reason = classify(row)
        symbol = str(row.get("tradingSymbol") or "").upper()
        record = {
            "symbol": symbol,
            "company_name": row.get("companyName"),
            "isin": row.get("isinCode"),
            "scrip_code": row.get("scripCode"),
            "industry": row.get("industry"),
            "group_name": row.get("groupName"),
            "reason": reason,
        }
        if not keep:
            reasons[reason] += 1
            rejected.append(record)
            continue
        if symbol in seen:
            reasons["duplicate_symbol"] += 1
            rejected.append({**record, "reason": "duplicate_symbol"})
            continue
        seen.add(symbol)
        if symbol in existing:
            reasons["already_held"] += 1
            rejected.append({**record, "reason": "already_held"})
            continue
        kept.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.rejected.parent.mkdir(parents=True, exist_ok=True)
    fields = ["symbol", "company_name", "isin", "scrip_code", "industry", "group_name", "reason"]
    for path, records in ((args.output, kept), (args.rejected, rejected)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    print(f"\nkept (candidate equities): {len(kept):,}")
    print(f"excluded: {len(rejected):,}")
    for reason, count in reasons.most_common():
        print(f"    {reason:<28} {count:>6,}")
    print(f"\nwrote {args.output}")
    print(f"wrote {args.rejected}   <- read this to check nothing real was dropped")

    with_industry = sum(1 for row in kept if row.get("industry") and row["industry"] != "NA")
    print(f"\ncandidates carrying an industry label: {with_industry:,} of {len(kept):,}")
    if with_industry < len(kept):
        # Flagged because the model has an industry embedding: symbols without
        # one fall back to a shared UNKNOWN bucket and lose that signal.
        print("    the remainder will need industry filled in from another source")


if __name__ == "__main__":
    main()
