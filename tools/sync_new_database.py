#!/usr/bin/env python3
"""Finish provisioning the new database: index membership + company_id columns.

provision_new_database.py created index_master and company_index but left them
EMPTY, and created the per-symbol price tables without a company_id column. This
script closes both gaps against an already-provisioned target.

What it does, in order:

  1. Copies index_master from the source database, keyed on index_name.
  2. Copies company_index, remapping BOTH foreign keys. Source and target
     company_id values are independent AUTO_INCREMENT sequences that happen to
     look similar, so copying the numbers straight across would attach the wrong
     companies to the wrong indices -- silently, and in a way that only shows up
     as degraded model context much later. Symbols and index names are the
     stable identifiers, so the remap goes through those.
  3. Adds company_id to every per-symbol price table that lacks it, and fills it
     from the company table.

Nothing is deleted, and every write is idempotent, so re-running is safe.

Usage:
    python tools/sync_new_database.py --source Stock_data --target Stock_market_new_data --dry-run
    python tools/sync_new_database.py --source Stock_data --target Stock_market_new_data

Connection settings come from the same environment variables as the rest of the
project: BRANCH_A_MYSQL_HOST, _PORT, _USER, _PASSWORD.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

try:
    import mysql.connector
except ImportError:
    sys.exit("mysql-connector-python is required:  pip install mysql-connector-python")

IDENTIFIER = re.compile(r"^[A-Za-z0-9_]{1,64}$")

# Tables that are not per-symbol price data and must be left alone by step 3.
NON_PRICE_TABLES = {"company", "company_index", "index_master", "app_settings"}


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


def table_exists(cursor, database: str, table: str) -> bool:
    cursor.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_schema = %s AND table_name = %s",
        (database, table),
    )
    return cursor.fetchone()[0] > 0


# --------------------------------------------------------------- index_master

def sync_index_master(source_cursor, target_cursor, source_db, dry_run: bool) -> dict[int, str]:
    """Copy indices across. Returns {source index_id: index_name}."""
    if not table_exists(source_cursor, source_db, "index_master"):
        print("  source has no index_master; nothing to copy")
        return {}

    source_cursor.execute("SELECT index_id, index_name, exchange FROM index_master")
    rows = source_cursor.fetchall()
    print(f"  source index_master rows: {len(rows)}")

    id_to_name: dict[int, str] = {}
    for index_id, index_name, exchange in rows:
        id_to_name[index_id] = index_name
        if not dry_run:
            target_cursor.execute(
                "INSERT INTO index_master (index_name, exchange) VALUES (%s, %s) "
                "ON DUPLICATE KEY UPDATE exchange = VALUES(exchange)",
                (index_name, exchange or "NSE"),
            )
    if rows:
        print("  indices: " + ", ".join(sorted(id_to_name.values())[:12])
              + (" ..." if len(id_to_name) > 12 else ""))
    return id_to_name


# -------------------------------------------------------------- company_index

def sync_company_index(source_cursor, target_cursor, source_db,
                       index_id_to_name: dict[int, str], dry_run: bool) -> None:
    if not table_exists(source_cursor, source_db, "company_index"):
        print("  source has no company_index; nothing to copy")
        return

    # Build the two translation maps from the STABLE identifiers.
    source_cursor.execute("SELECT company_id, symbol FROM company")
    source_company_to_symbol = {cid: str(symbol).upper() for cid, symbol in source_cursor.fetchall()}

    target_cursor.execute("SELECT company_id, symbol FROM company")
    target_symbol_to_company = {str(symbol).upper(): cid for cid, symbol in target_cursor.fetchall()}

    target_cursor.execute("SELECT index_id, index_name FROM index_master")
    target_name_to_index = {name: iid for iid, name in target_cursor.fetchall()}
    if dry_run:
        # Step 1 wrote nothing, so the target index table is still empty and
        # every name would be reported missing -- an alarming warning about a
        # problem that does not exist. Preview against what step 1 WOULD have
        # inserted instead. The id is a placeholder; dry-run never uses it.
        for name in index_id_to_name.values():
            target_name_to_index.setdefault(name, -1)

    source_cursor.execute("SELECT company_id, index_id, from_date, to_date FROM company_index")
    rows = source_cursor.fetchall()
    print(f"  source company_index rows: {len(rows)}")

    written = 0
    missing_company: set[str] = set()
    missing_index: set[str] = set()
    for company_id, index_id, from_date, to_date in rows:
        symbol = source_company_to_symbol.get(company_id)
        index_name = index_id_to_name.get(index_id)
        if symbol is None or index_name is None:
            continue
        # The new database holds only the 519 resolved symbols, so memberships
        # for companies outside that set are expected drops, not errors.
        new_company = target_symbol_to_company.get(symbol)
        new_index = target_name_to_index.get(index_name)
        if new_company is None:
            missing_company.add(symbol)
            continue
        if new_index is None:
            missing_index.add(index_name)
            continue
        if not dry_run:
            target_cursor.execute(
                "INSERT INTO company_index (company_id, index_id, from_date, to_date) "
                "VALUES (%s, %s, %s, %s) "
                "ON DUPLICATE KEY UPDATE to_date = VALUES(to_date)",
                (new_company, new_index, from_date, to_date),
            )
        written += 1

    print(f"  memberships mapped: {written}")
    if missing_company:
        print(f"  skipped {len(missing_company)} symbols not in the new database "
              f"(expected -- it holds only the resolved 519)")
    if missing_index:
        print("  WARNING: indices missing in target: " + ", ".join(sorted(missing_index)))


# ------------------------------------------------------- price table company_id

def backfill_company_id(target_cursor, target_db, dry_run: bool) -> None:
    target_cursor.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = %s AND table_type = 'BASE TABLE'",
        (target_db,),
    )
    tables = [row[0] for row in target_cursor.fetchall() if row[0] not in NON_PRICE_TABLES]

    target_cursor.execute(
        "SELECT table_name FROM information_schema.columns "
        "WHERE table_schema = %s AND column_name = 'company_id'",
        (target_db,),
    )
    already = {row[0] for row in target_cursor.fetchall()}

    # Map table name -> company_id using the SAME flattening the loaders use
    # (lowercase, '&' dropped), so M&M's rows land in `mm`.
    target_cursor.execute("SELECT company_id, symbol FROM company")
    table_to_company = {
        re.sub(r"[^a-z0-9_]", "", str(symbol).lower().replace("&", "")): cid
        for cid, symbol in target_cursor.fetchall()
    }

    needs_column = [t for t in tables if t not in already]
    print(f"  price tables: {len(tables)}; missing company_id: {len(needs_column)}")

    unmapped: list[str] = []
    altered = filled = 0
    for table in tables:
        company_id = table_to_company.get(table)
        if company_id is None:
            unmapped.append(table)
            continue
        if dry_run:
            continue
        if table not in already:
            target_cursor.execute(
                f"ALTER TABLE `{table}` ADD COLUMN company_id INT NULL AFTER id, "
                f"ADD KEY idx_company (company_id)"
            )
            altered += 1
        # Only touch rows that need it, so re-running costs nothing.
        target_cursor.execute(
            f"UPDATE `{table}` SET company_id = %s WHERE company_id IS NULL OR company_id <> %s",
            (company_id, company_id),
        )
        filled += target_cursor.rowcount

    if not dry_run:
        print(f"  columns added: {altered}; rows stamped: {filled}")
    if unmapped:
        print(f"  WARNING: {len(unmapped)} tables have no matching company row and were left "
              f"untouched: " + ", ".join(sorted(unmapped)[:15])
              + (" ..." if len(unmapped) > 15 else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Existing database to copy from")
    parser.add_argument("--target", required=True, help="New database to complete")
    parser.add_argument("--dry-run", action="store_true", help="Report only, change nothing")
    args = parser.parse_args()

    for name in (args.source, args.target):
        if not IDENTIFIER.fullmatch(name):
            sys.exit(f"Refusing unsafe database name: {name!r}")
    if args.source == args.target:
        sys.exit("Source and target are the same database.")

    source = connect(args.source)
    target = connect(args.target)
    source_cursor = source.cursor()
    target_cursor = target.cursor()

    try:
        print("index_master")
        index_map = sync_index_master(source_cursor, target_cursor, args.source, args.dry_run)
        if not args.dry_run:
            target.commit()

        print("company_index")
        sync_company_index(source_cursor, target_cursor, args.source, index_map, args.dry_run)
        if not args.dry_run:
            target.commit()

        print("price tables")
        backfill_company_id(target_cursor, args.target, args.dry_run)
        if not args.dry_run:
            target.commit()
    finally:
        source.close()
        target.close()

    print("\nDry run: nothing was written." if args.dry_run else "\nDone.")


if __name__ == "__main__":
    main()
