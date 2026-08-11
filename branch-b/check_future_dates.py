"""
Scope how widespread future-dated rows are across the local MySQL stock_data DB.

Run directly on this machine (local MySQL, port 3306), not inside Docker.

Usage:
    pip install pymysql
    python check_future_dates.py
"""

import pymysql

HOST = "127.0.0.1"
PORT = 3306
USER = "root"
PASSWORD = "Madhura@2105"
DATABASE = "stock_data"

CUTOFF = "2026-08-11 23:59:59"


def find_date_column(cur, table):
    cur.execute(f"SHOW COLUMNS FROM `{table}`")
    cols = [row[0] for row in cur.fetchall()]
    for candidate in ("record_date", "datetime", "date_time", "timestamp", "ts", "dt", "date"):
        if candidate in cols:
            return candidate
    return None


def main():
    conn = pymysql.connect(host=HOST, port=PORT, user=USER, password=PASSWORD, database=DATABASE)
    try:
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [row[0] for row in cur.fetchall()]
            print(f"Scanning {len(tables)} tables for rows after {CUTOFF}...\n")

            offenders = []
            skipped = []
            for i, table in enumerate(tables, 1):
                date_col = find_date_column(cur, table)
                if not date_col:
                    skipped.append(table)
                    continue
                try:
                    cur.execute(
                        f"SELECT COUNT(*), MIN(`{date_col}`), MAX(`{date_col}`) "
                        f"FROM `{table}` WHERE `{date_col}` > %s",
                        (CUTOFF,),
                    )
                    count, min_d, max_d = cur.fetchone()
                except Exception as e:
                    print(f"  [{i}/{len(tables)}] {table}: query failed ({e})")
                    continue
                if count:
                    offenders.append((table, count, min_d, max_d))
                    print(f"  [{i}/{len(tables)}] {table}: {count} future rows, {min_d} .. {max_d}")

            print(f"\n=== Summary: {len(offenders)} / {len(tables)} tables have future-dated rows ===")
            for table, count, min_d, max_d in offenders:
                print(f"  {table}: {count} rows, {min_d} .. {max_d}")
            if skipped:
                print(f"\n({len(skipped)} tables skipped - no recognizable date column, e.g. metadata tables)")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
