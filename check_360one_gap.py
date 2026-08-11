"""
Diagnose the missing-minute-bar gap for 360one_minute around 2020-04-01.

Run this directly on the RTX 4090 machine (where MySQL lives), not inside
the branch-b container.

Usage:
    pip install pymysql
    python check_360one_gap.py
"""

import pymysql

# Same creds baked into branch-b/Dockerfile, but from the host, MySQL is on
# localhost, not host.docker.internal.
HOST = "127.0.0.1"
PORT = 3307
USER = "root"
PASSWORD = "Madhura@2105"
DATABASE = "stock_data"

TABLE = "360one_minute"
CONTROL_TABLE = "reliance_minute"  # any symbol you know has clean data, adjust if needed
CENTER_DATE = "2020-04-01"


def get_columns(cur, table):
    cur.execute(f"SHOW COLUMNS FROM `{table}`")
    return [row[0] for row in cur.fetchall()]


def find_datetime_col(cols):
    for candidate in ("datetime", "date_time", "timestamp", "ts", "dt"):
        if candidate in cols:
            return candidate, "datetime"
    if "date" in cols and "time" in cols:
        return ("date", "time"), "split"
    raise RuntimeError(f"Couldn't find a date/time column among: {cols}")


def daily_counts(cur, table, dt_col, mode, start, end):
    if mode == "datetime":
        query = f"""
            SELECT DATE(`{dt_col}`) AS d, COUNT(*) AS n,
                   MIN(`{dt_col}`) AS first_bar, MAX(`{dt_col}`) AS last_bar
            FROM `{table}`
            WHERE `{dt_col}` >= %s AND `{dt_col}` < %s
            GROUP BY DATE(`{dt_col}`)
            ORDER BY d
        """
        cur.execute(query, (start, end))
    else:
        date_col, time_col = dt_col
        query = f"""
            SELECT `{date_col}` AS d, COUNT(*) AS n,
                   MIN(`{time_col}`) AS first_bar, MAX(`{time_col}`) AS last_bar
            FROM `{table}`
            WHERE `{date_col}` >= %s AND `{date_col}` < %s
            GROUP BY `{date_col}`
            ORDER BY d
        """
        cur.execute(query, (start, end))
    return cur.fetchall()


def main():
    conn = pymysql.connect(host=HOST, port=PORT, user=USER, password=PASSWORD, database=DATABASE)
    try:
        with conn.cursor() as cur:
            print(f"=== Columns in {TABLE} ===")
            cols = get_columns(cur, TABLE)
            print(cols)
            dt_col, mode = find_datetime_col(cols)

            print(f"\n=== Daily bar counts for {TABLE}, 2020-03-25 to 2020-04-08 ===")
            rows = daily_counts(cur, TABLE, dt_col, mode, "2020-03-25", "2020-04-08")
            for r in rows:
                print(r)
            if not any(str(r[0]) == CENTER_DATE for r in rows):
                print(f"\n>>> CONFIRMED: no rows at all for {TABLE} on {CENTER_DATE}")
            else:
                print(f"\n>>> {TABLE} DOES have rows on {CENTER_DATE} - check bar count for gaps")

            # Compare against a control table with (presumably) clean data
            try:
                control_cols = get_columns(cur, CONTROL_TABLE)
                cdt_col, cmode = find_datetime_col(control_cols)
                print(f"\n=== Daily bar counts for {CONTROL_TABLE} (control), same range ===")
                crows = daily_counts(cur, CONTROL_TABLE, cdt_col, cmode, "2020-03-25", "2020-04-08")
                for r in crows:
                    print(r)
            except Exception as e:
                print(f"\n(Skipping control table comparison: {e})")

            # Total row count and date range for 360one_minute overall
            if mode == "datetime":
                cur.execute(f"SELECT MIN(`{dt_col}`), MAX(`{dt_col}`), COUNT(*) FROM `{TABLE}`")
            else:
                date_col, _ = dt_col
                cur.execute(f"SELECT MIN(`{date_col}`), MAX(`{date_col}`), COUNT(*) FROM `{TABLE}`")
            print(f"\n=== Overall range for {TABLE} ===")
            print(cur.fetchone())

    finally:
        conn.close()


if __name__ == "__main__":
    main()
