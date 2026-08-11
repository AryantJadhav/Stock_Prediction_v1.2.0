"""
Delete future-dated rows (after today) from the 39 tables identified by
check_future_dates.py. Run on this machine, local MySQL port 3306.

Usage:
    python clean_future_dates.py
"""

import pymysql

HOST = "127.0.0.1"
PORT = 3306
USER = "root"
PASSWORD = "Madhura@2105"
DATABASE = "stock_data"

CUTOFF = "2026-08-11 23:59:59"

TABLES = [
    "ablbl", "akzoindia", "anthem", "arem", "arem_new", "canhlife", "choicein",
    "cpplus", "emmvee", "enrin", "groww", "gujgasltd", "gvtd", "gvtd_new",
    "hdbfs", "iciciamc", "jainrec", "jkbank", "jkbank_new", "jswcement",
    "lenskart", "lgeindia", "ltim", "meesho", "mm", "mm_new", "mmfin",
    "mmfin_new", "nestleind", "neulandlab", "news_features", "pinelabs",
    "piramalfin", "pwl", "sobha", "tatacap", "tennind", "tmcv", "travelfood",
]


def find_date_column(cur, table):
    cur.execute(f"SHOW COLUMNS FROM `{table}`")
    cols = [row[0] for row in cur.fetchall()]
    for candidate in ("record_date", "datetime", "date_time", "timestamp", "ts", "dt", "date"):
        if candidate in cols:
            return candidate
    return None


def main():
    conn = pymysql.connect(host=HOST, port=PORT, user=USER, password=PASSWORD, database=DATABASE)
    total_deleted = 0
    try:
        with conn.cursor() as cur:
            for i, table in enumerate(TABLES, 1):
                date_col = find_date_column(cur, table)
                if not date_col:
                    print(f"[{i}/{len(TABLES)}] {table}: no date column found, skipping")
                    continue
                cur.execute(f"DELETE FROM `{table}` WHERE `{date_col}` > %s", (CUTOFF,))
                deleted = cur.rowcount
                total_deleted += deleted
                print(f"[{i}/{len(TABLES)}] {table}: deleted {deleted} rows")
            conn.commit()
        print(f"\nDone. Total rows deleted: {total_deleted}")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
