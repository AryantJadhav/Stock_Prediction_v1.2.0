#!/usr/bin/env python3
"""Provision a fresh MySQL database with the same shape as stock_data.

What it does, in order:

  1. Creates the target database if absent.
  2. Creates company / company_index / index_master with the columns the existing
     branch-a and branch-b code already reads (see contextual_tfrecord_builder's
     "SELECT company_id, symbol, exchange, sector, industry, sub_industry,
     market_cap FROM company"). Anything narrower would break those readers.
  3. Copies company metadata across from the existing database for every symbol
     in data/sharekhan_scrip_codes.json. Sector and industry come from there
     rather than being invented -- a wrong sector silently corrupts branch-a's
     context embeddings, which is worse than a missing one.
  4. Adds a scrip_code column and fills it from the resolved Sharekhan codes, so
     live-feed subscriptions can look up a symbol without a second service.
  5. Optionally creates one empty OHLCV table per symbol, matching the naming and
     column aliases the loaders accept.

Symbols present in the scrip-code file but absent from the source database are
reported, not silently skipped -- they are the ones that will need sector data
filled in by hand.

Nothing is deleted. Re-running is safe: creates use IF NOT EXISTS and inserts
use ON DUPLICATE KEY UPDATE.

Usage:
    python tools/provision_new_database.py --target stock_data_v2
    python tools/provision_new_database.py --target stock_data_v2 --with-price-tables
    python tools/provision_new_database.py --target stock_data_v2 --dry-run

Connection settings are read from the same environment variables the rest of the
project uses:
    BRANCH_A_MYSQL_HOST, BRANCH_A_MYSQL_PORT, BRANCH_A_MYSQL_USER,
    BRANCH_A_MYSQL_PASSWORD, BRANCH_A_MYSQL_DATABASE (the SOURCE database)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

try:
    import mysql.connector
except ImportError:
    sys.exit("mysql-connector-python is required:  pip install mysql-connector-python")

IDENTIFIER = re.compile(r"^[A-Za-z0-9_]{1,64}$")
SCRIP_FILE = Path(__file__).resolve().parent.parent / "data" / "sharekhan_scrip_codes.json"

SCHEMA = {
    "index_master": """
        CREATE TABLE IF NOT EXISTS index_master (
            index_id   INT AUTO_INCREMENT PRIMARY KEY,
            index_name VARCHAR(128) NOT NULL UNIQUE,
            exchange   VARCHAR(16)  DEFAULT 'NSE'
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "company": """
        CREATE TABLE IF NOT EXISTS company (
            company_id   INT AUTO_INCREMENT PRIMARY KEY,
            symbol       VARCHAR(32)  NOT NULL UNIQUE,
            company_name VARCHAR(255),
            exchange     VARCHAR(16)  DEFAULT 'NSE',
            sector       VARCHAR(128),
            industry     VARCHAR(128),
            sub_industry VARCHAR(128),
            market_cap   BIGINT,
            scrip_code   VARCHAR(32),
            isin         VARCHAR(24),
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_company_scrip (scrip_code)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    "company_index": """
        CREATE TABLE IF NOT EXISTS company_index (
            id         INT AUTO_INCREMENT PRIMARY KEY,
            company_id INT  NOT NULL,
            index_id   INT  NOT NULL,
            from_date  DATE NOT NULL,
            to_date    DATE NULL,
            UNIQUE KEY uq_membership (company_id, index_id, from_date),
            FOREIGN KEY (company_id) REFERENCES company(company_id) ON DELETE CASCADE,
            FOREIGN KEY (index_id)   REFERENCES index_master(index_id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
}

# Column names chosen to match what tfrecord_builder.load_ohlcv accepts without
# aliasing, so these tables are readable by the existing loaders as-is.
PRICE_TABLE = """
    CREATE TABLE IF NOT EXISTS `{table}` (
        id     BIGINT AUTO_INCREMENT PRIMARY KEY,
        date   DATETIME NOT NULL,
        open   DECIMAL(18,4) NOT NULL,
        high   DECIMAL(18,4) NOT NULL,
        low    DECIMAL(18,4) NOT NULL,
        close  DECIMAL(18,4) NOT NULL,
        volume BIGINT DEFAULT 0,
        UNIQUE KEY uq_bar (date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


def connect(database: str | None):
    required = ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        sys.exit("Missing MySQL configuration: " + ", ".join(missing))
    return mysql.connector.connect(
        host=os.environ["BRANCH_A_MYSQL_HOST"],
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        database=database,
        connection_timeout=15,
    )


def load_scrip_codes() -> dict[str, str]:
    if not SCRIP_FILE.exists():
        sys.exit(f"{SCRIP_FILE} not found. Run the scrip-code resolution first.")
    payload = json.loads(SCRIP_FILE.read_text(encoding="utf-8"))
    resolved = payload.get("resolved") or {}
    if not resolved:
        sys.exit(f"{SCRIP_FILE} has no resolved symbols.")
    return {symbol.upper(): str(code) for symbol, code in resolved.items()}


def table_name_for(symbol: str) -> str:
    """Mirror the existing convention: lowercase, non-alphanumerics to underscore.

    stock_data stores M&M's bars in a table called `mm`, so the same flattening
    is applied here rather than inventing a new scheme.
    """
    return re.sub(r"[^a-z0-9_]", "", symbol.lower().replace("&", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True, help="Name of the new database to create/populate")
    parser.add_argument("--source", default=os.environ.get("BRANCH_A_MYSQL_DATABASE"),
                        help="Existing database to copy company metadata from (default: BRANCH_A_MYSQL_DATABASE)")
    parser.add_argument("--with-price-tables", action="store_true",
                        help="Also create one empty OHLCV table per symbol")
    parser.add_argument("--dry-run", action="store_true", help="Report what would happen, change nothing")
    args = parser.parse_args()

    for name in (args.target, args.source or ""):
        if name and not IDENTIFIER.fullmatch(name):
            sys.exit(f"Refusing unsafe database name: {name!r}")

    scrip_codes = load_scrip_codes()
    print(f"Scrip codes loaded: {len(scrip_codes)} symbols")

    # --- read source metadata ------------------------------------------------
    source_rows: dict[str, dict] = {}
    if args.source:
        connection = connect(args.source)
        try:
            cursor = connection.cursor(dictionary=True)
            cursor.execute(
                "SELECT symbol, exchange, sector, industry, sub_industry, market_cap FROM company")
            for row in cursor.fetchall():
                source_rows[str(row["symbol"]).upper()] = row
            print(f"Source '{args.source}' company rows: {len(source_rows)}")
        except mysql.connector.Error as error:
            print(f"WARNING: could not read source metadata ({error}); "
                  "sector/industry will be left NULL")
        finally:
            connection.close()
    else:
        print("No --source given; sector/industry will be left NULL")

    # Resolve each scrip-code symbol to its row in the source database.
    #
    # The scrip-code file carries sanitised names (M_M), because branch-b strips
    # '&' for MLflow parameter safety, while the source database stores the real
    # ticker (M&M). Try the exact name first, then the '&' form, and only when
    # that form genuinely exists -- so this can never invent a match. The source
    # spelling wins for the new row, keeping the new database consistent with the
    # old one and with anything already querying by symbol.
    resolved_rows: dict[str, tuple[str, dict]] = {}
    unmatched: list[str] = []
    for symbol in scrip_codes:
        if symbol in source_rows:
            resolved_rows[symbol] = (symbol, source_rows[symbol])
            continue
        ampersand = symbol.replace("_", "&")
        if "_" in symbol and ampersand in source_rows:
            resolved_rows[symbol] = (ampersand, source_rows[ampersand])
            continue
        unmatched.append(symbol)

    via_ampersand = {key: name for key, (name, _) in resolved_rows.items() if name != key}
    print(f"Sector data available for {len(resolved_rows)}; missing for {len(unmatched)}")
    if via_ampersand:
        print("  Matched via '&': "
              + ", ".join(f"{key}->{name}" for key, name in sorted(via_ampersand.items())))
    if unmatched:
        print("  Missing: " + ", ".join(sorted(unmatched)[:25])
              + (" ..." if len(unmatched) > 25 else ""))

    if args.dry_run:
        print("\nDry run: nothing was created or written.")
        return

    # --- create schema -------------------------------------------------------
    server = connect(None)
    cursor = server.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{args.target}` "
                   "DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    server.commit()
    server.close()
    print(f"Database '{args.target}' ready")

    target = connect(args.target)
    cursor = target.cursor()
    # index_master before company_index, which has a foreign key onto it.
    for name in ("index_master", "company", "company_index"):
        cursor.execute(SCHEMA[name])
    target.commit()
    print("Tables created: index_master, company, company_index")

    # --- populate company ----------------------------------------------------
    inserted = 0
    for symbol, scrip_code in sorted(scrip_codes.items()):
        # Prefer the source database's own spelling of the ticker (M&M, not M_M)
        # so existing queries against `company` keep working unchanged.
        canonical, meta = resolved_rows.get(symbol, (symbol, {}))
        cursor.execute(
            """
            INSERT INTO company (symbol, exchange, sector, industry, sub_industry, market_cap, scrip_code)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                exchange     = VALUES(exchange),
                sector       = COALESCE(VALUES(sector), sector),
                industry     = COALESCE(VALUES(industry), industry),
                sub_industry = COALESCE(VALUES(sub_industry), sub_industry),
                market_cap   = COALESCE(VALUES(market_cap), market_cap),
                scrip_code   = VALUES(scrip_code)
            """,
            (canonical, meta.get("exchange") or "NSE", meta.get("sector"), meta.get("industry"),
             meta.get("sub_industry"), meta.get("market_cap"), scrip_code),
        )
        inserted += 1
    target.commit()
    print(f"company rows written: {inserted}")

    # --- optional per-symbol price tables ------------------------------------
    if args.with_price_tables:
        created = 0
        for symbol in sorted(scrip_codes):
            canonical = resolved_rows.get(symbol, (symbol, {}))[0]
            table = table_name_for(canonical)
            if not table:
                print(f"  skipped {symbol}: no usable table name")
                continue
            cursor.execute(PRICE_TABLE.format(table=table))
            created += 1
        target.commit()
        print(f"price tables created: {created}")

    cursor.execute("SELECT COUNT(*) FROM company")
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM company WHERE sector IS NULL")
    without_sector = cursor.fetchone()[0]
    target.close()

    print(f"\nDone. '{args.target}'.company has {total} rows, {without_sector} without a sector.")
    if without_sector:
        print("Those need sector/industry filled in before branch-a context features "
              "are meaningful for them.")


if __name__ == "__main__":
    main()
