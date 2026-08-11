#!/usr/bin/env python3
"""Add the filtered NSE equities to Stock_market_new_data.

Takes `data/nse_equity_candidates.csv` from filter_nse_equities.py and inserts
each symbol into `company`, then creates its empty OHLCV table. The existing
"Download historical data" button then picks them up automatically, because the
ingestion reads its symbol list from `company`.

No pre-verification against Sharekhan. It would mean reproducing the broker
session, token handling and SDK in Python purely to ask a question the download
answers anyway: a symbol Sharekhan will not serve simply ends up with an empty
table, and `--report` counts those afterwards. One code path talking to the
broker is worth more than an early answer.

Nothing is deleted and re-running is safe: inserts use ON DUPLICATE KEY UPDATE
and table creation uses IF NOT EXISTS.

    python tools/add_nse_equities.py --dry-run
    python tools/add_nse_equities.py
    python tools/add_nse_equities.py --report
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import mysql.connector
except ImportError:
    sys.exit("mysql-connector-python is required:  pip install mysql-connector-python")

IDENTIFIER = re.compile(r"^[A-Za-z0-9_]{1,64}$")

# Mirrors the ingestion's naming rule exactly. Getting this wrong creates tables
# nothing writes to, and the symbol looks permanently empty -- which is how
# BAJAJ-AUTO and NAM-INDIA appeared to be missing when their data was there all
# along under bajajauto and namindia.
def table_name_for(symbol: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", symbol.lower().replace("&", ""))


PRICE_TABLE = """
    CREATE TABLE IF NOT EXISTS `{table}` (
        id         BIGINT AUTO_INCREMENT PRIMARY KEY,
        company_id INT NULL,
        date       DATETIME NOT NULL,
        open       DECIMAL(18,4) NOT NULL,
        high       DECIMAL(18,4) NOT NULL,
        low        DECIMAL(18,4) NOT NULL,
        close      DECIMAL(18,4) NOT NULL,
        volume     BIGINT DEFAULT 0,
        UNIQUE KEY uq_bar (date),
        KEY idx_company (company_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


def connect(database: str):
    for name in ("BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD"):
        if not os.environ.get(name):
            sys.exit(f"missing environment variable: {name}")
    return mysql.connector.connect(
        host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=database,
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=15,
    )


def report(connection) -> None:
    """Which symbols have data and which do not, after a download."""
    cursor = connection.cursor(dictionary=True)
    cursor.execute("SELECT symbol FROM company ORDER BY symbol")
    symbols = [str(row["symbol"]) for row in cursor.fetchall()]

    cursor.execute("SELECT table_name, table_rows FROM information_schema.tables "
                   "WHERE table_schema = DATABASE()")
    rows = {str(row["table_name"]).lower(): int(row["table_rows"] or 0)
            for row in cursor.fetchall()}

    with_data, empty, missing = [], [], []
    for symbol in symbols:
        table = table_name_for(symbol)
        if table not in rows:
            missing.append(symbol)
        elif rows[table] > 0:
            with_data.append(symbol)
        else:
            empty.append(symbol)

    print(f"companies:        {len(symbols):,}")
    print(f"  with data:      {len(with_data):,}")
    print(f"  empty table:    {len(empty):,}")
    print(f"  no table:       {len(missing):,}")
    if empty:
        destination = Path("data/symbols_without_data.csv")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["symbol"])
            writer.writerows([[symbol] for symbol in empty])
        print(f"\nwrote {destination}")
        print("  These are symbols Sharekhan served no bars for -- usually recently")
        print("  listed, suspended, or delisted. Worth reviewing before removing.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path,
                        default=Path("data/nse_equity_candidates.csv"))
    parser.add_argument("--database", default=os.environ.get("MARKET_DB", "Stock_market_new_data"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true",
                        help="Report data coverage instead of adding anything")
    parser.add_argument("--limit", type=int, default=0, help="Add only the first N")
    args = parser.parse_args()

    if not IDENTIFIER.fullmatch(args.database):
        sys.exit(f"refusing unsafe database name: {args.database!r}")

    connection = connect(args.database)
    try:
        if args.report:
            report(connection)
            return

        if not args.candidates.exists():
            sys.exit(f"{args.candidates} not found — run filter_nse_equities.py first")

        with args.candidates.open(encoding="utf-8") as handle:
            candidates = list(csv.DictReader(handle))
        if args.limit:
            candidates = candidates[:args.limit]
        print(f"candidates: {len(candidates):,}")

        cursor = connection.cursor()
        cursor.execute("SELECT UPPER(symbol) FROM company")
        existing = {str(row[0]) for row in cursor.fetchall()}
        print(f"already in company: {len(existing):,}")

        outcomes = Counter()
        to_add = []
        for row in candidates:
            symbol = str(row.get("symbol") or "").strip().upper()
            if not symbol:
                outcomes["blank_symbol"] += 1
                continue
            if symbol in existing:
                outcomes["already_present"] += 1
                continue
            table = table_name_for(symbol)
            if not table:
                # A symbol of only punctuation would map to an empty table name
                # and silently collide with everything else that does.
                outcomes["unusable_table_name"] += 1
                continue
            to_add.append((symbol, row, table))

        print(f"to add: {len(to_add):,}")
        for reason, count in outcomes.most_common():
            print(f"    {reason:<24} {count:>6,}")

        if args.dry_run:
            print("\nDry run: nothing written.")
            for symbol, row, table in to_add[:10]:
                print(f"    {symbol:<14} {table:<16} scrip={row.get('scrip_code')}  "
                      f"{str(row.get('industry'))[:34]}")
            if len(to_add) > 10:
                print(f"    ... and {len(to_add) - 10:,} more")
            return

        inserted = tables = 0
        for symbol, row, table in to_add:
            # sector and sub_industry are left NULL: Sharekhan's master carries
            # `industry` but no sector, and inventing one would put a fabricated
            # category into the model's sector embedding. NULL becomes the
            # shared UNKNOWN bucket, which is honest.
            cursor.execute(
                """
                INSERT INTO company (symbol, company_name, exchange, industry, scrip_code, isin)
                VALUES (%s, %s, 'NSE', %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    company_name = COALESCE(VALUES(company_name), company_name),
                    industry     = COALESCE(VALUES(industry), industry),
                    scrip_code   = VALUES(scrip_code),
                    isin         = COALESCE(VALUES(isin), isin)
                """,
                (symbol,
                 (row.get("company_name") or None),
                 (row.get("industry") if row.get("industry") not in ("", "NA") else None),
                 (row.get("scrip_code") or None),
                 (row.get("isin") or None)),
            )
            inserted += 1
            cursor.execute(PRICE_TABLE.format(table=table))
            tables += 1
            if inserted % 200 == 0:
                connection.commit()
                print(f"    {inserted:,} / {len(to_add):,}")
        connection.commit()

        cursor.execute("SELECT COUNT(*) FROM company")
        total = cursor.fetchone()[0]
        print(f"\ninserted {inserted:,} companies, created {tables:,} tables")
        print(f"company now holds {total:,} symbols")
        print("\nNext: press 'Download historical data' in the app.")
        print("  Sharekhan serves roughly 10 trading days of intraday, so the new")
        print("  symbols start shallow and deepen with each daily run.")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
