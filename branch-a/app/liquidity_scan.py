"""Measure whether a symbol trades enough to carry an intraday signal.

WHY THIS EXISTS

3MINDIA at 1h finished twenty epochs, predicted BEARISH for all 162 test cases,
and scored macro F1 0.0922 against a trivial baseline of 0.2711 -- worse than
always guessing the majority class. It was saved and logged as a success.

The cause was not the model. 3M India trades about 4,500 shares a day at roughly
Rs 35,805 a share -- around twelve shares a minute across a 375-minute session.
Most of its 1-minute bars contain no trade at all. An hourly candle built from a
handful of prints has no price path in it for the GAF to encode, and the
volatility estimate that sets the label band is measuring bid-ask bounce rather
than information. The labels had no content, so neither could the model.

Nothing downstream could have caught that. The builder happily produced shards,
the trainer happily consumed them, and the only signal that something was wrong
was a number in a log that looked like every other number in that log.

This module answers the question BEFORE anything is built: does this symbol
trade enough, at this timeframe, to be worth a model? It is read-only, needs no
GPU, and scanning the whole universe costs minutes rather than the months the
grid would have spent finding out the expensive way.

WHAT IT DOES NOT DO

It does not choose the thresholds. It reports the distribution so the floor can
be set from what is actually in the database rather than from a guess. A cut-off
invented before looking at the data is exactly the kind of assumption that put
3MINDIA into a training run in the first place.

Output goes to ./liquidity.csv in the repository, NOT to the artifacts folder.
Artifacts hold what the Linux and Docker halves produce and consume; this is a
small table read on Windows to make a threshold decision.

Usage:
    python -m app.liquidity_scan                          # every company in MySQL
    python -m app.liquidity_scan --tables AXISBANK,3MINDIA
    python -m app.liquidity_scan --output D:\\somewhere\\else.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import mysql.connector

from .artifacts import writable_output
from .env_config import apply_env_file, database_host, describe_source, require

# Hyphens are ALLOWED. Two real tables in this database are `bajaj-auto` and
# `nam-india`, taken from NSE symbols that contain a hyphen, and a letters-and-
# underscores-only guard rejected both -- silently dropping two companies from a
# scan that reported success.
#
# Safe because every use is backtick-quoted, and a backtick is the one character
# that could escape those quotes. It is excluded here, so the guard still does
# the job it exists for.
TABLE_NAME = re.compile(r"^[A-Za-z0-9_$.-]{1,64}$")

# Minutes per bar. 1d is handled separately -- its bar count is the number of
# trading days, not a division of the session.
TIMEFRAME_MINUTES = {"3m": 3, "5m": 5, "15m": 15, "45m": 45, "1h": 60}
TIMEFRAMES = ("3m", "5m", "15m", "45m", "1h", "1d")

# NSE continuous session: 09:15 to 15:30.
SESSION_MINUTES = 375

# Must match phase1_tfrecord_builder / phase1_training, or the window estimate
# describes a dataset nobody is going to build.
WINDOW_SIZE = 60
HORIZON_BARS = {"3m": 5, "5m": 5, "15m": 4, "45m": 3, "1h": 3, "1d": 3}
# The builder's chronological split. Only the train share matters here, since
# that is what the training floor is expressed in.
TRAIN_SHARE = 0.70


def connect():
    require("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_DATABASE",
            "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    host, _ = database_host()
    return mysql.connector.connect(
        host=host,
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=os.environ["BRANCH_A_MYSQL_DATABASE"],
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=30,
    )


def resolve_columns(cursor, table: str) -> dict[str, str]:
    """Map logical names to this table's real column names.

    The same alias set the builders use. Tables in this database were created by
    more than one tool over time and do not all agree on `timestamp` versus
    `record_date`, so resolving rather than assuming is the difference between a
    scan that covers the universe and one that covers half of it.
    """
    cursor.execute(f"SHOW COLUMNS FROM `{table}`")
    columns = {str(row[0]).lower(): str(row[0]) for row in cursor.fetchall()}
    aliases = {
        "timestamp": ("record_date", "date", "timestamp"),
        "close": ("close_price", "close"),
        "volume": ("volume",),
    }
    selected: dict[str, str] = {}
    for logical, candidates in aliases.items():
        column = next((columns[name] for name in candidates if name in columns), None)
        if column is None:
            raise ValueError(f"{table}: no column for {logical} "
                             f"(tried {', '.join(candidates)})")
        selected[logical] = column
    return selected


def scan_table(table: str) -> dict:
    """One symbol's liquidity profile.

    The aggregation happens IN SQL, deliberately. A full-history minute table is
    millions of rows; pulling them into pandas to count them would move gigabytes
    across the wire per symbol and turn a minutes-long scan into an hours-long
    one. GROUP BY reduces it to one row per trading day -- a few hundred -- and
    Python does the rest.
    """
    if not TABLE_NAME.fullmatch(table):
        raise ValueError(f"unsafe table name: {table!r}")

    connection = connect()
    try:
        cursor = connection.cursor()
        column = resolve_columns(cursor, table)
        cursor.execute(
            f"SELECT DATE(`{column['timestamp']}`) AS day, "
            f"       COUNT(*) AS bars, "
            f"       SUM(COALESCE(`{column['volume']}`, 0)) AS shares, "
            f"       SUM(`{column['close']}` * COALESCE(`{column['volume']}`, 0)) AS value, "
            f"       SUM(COALESCE(`{column['volume']}`, 0) = 0) AS empty_bars "
            f"FROM `{table}` "
            f"WHERE `{column['timestamp']}` IS NOT NULL AND `{column['close']}` > 0 "
            f"GROUP BY day ORDER BY day"
        )
        days = cursor.fetchall()
    finally:
        connection.close()

    if not days:
        return {"table": table, "status": "empty", "trading_days": 0, "rows_total": 0}

    bars_per_day = [int(row[1]) for row in days]
    values = [float(row[3] or 0.0) for row in days]
    rows_total = sum(bars_per_day)
    empty_bars = sum(int(row[4] or 0) for row in days)

    profile = {
        "table": table,
        "status": "ok",
        "first_day": str(days[0][0]),
        "last_day": str(days[-1][0]),
        "trading_days": len(days),
        "rows_total": rows_total,
        # MEDIAN, not mean. A single unusual day -- a listing, an index
        # rebalance, a block deal -- moves the mean enough to lift a thin stock
        # over any threshold. The median describes the typical day, which is
        # what the model will actually spend its time looking at.
        "median_bars_per_day": round(statistics.median(bars_per_day), 1),
        "median_daily_value": round(statistics.median(values), 0),
        "zero_volume_pct": round(100.0 * empty_bars / rows_total, 2) if rows_total else 0.0,
        # 375 means every minute of the session traded. Far below that means the
        # bars that do exist are stitched from sparse prints.
        "session_coverage_pct": round(100.0 * statistics.median(bars_per_day)
                                      / SESSION_MINUTES, 1),
    }
    profile.update(estimate_windows(days))
    return profile


def estimate_windows(days: list) -> dict:
    """Estimated TRAIN windows per timeframe, without building anything.

    Resampling drops empty buckets, so the bars a timeframe yields on one day is
    at most the number of distinct source minutes that day, and at most the
    number of buckets the session divides into. Taking the smaller of the two per
    day and summing is an UPPER BOUND on the bars available.

    An upper bound is the right kind of error here. This number is used to
    REJECT, so being generous means a symbol is only rejected when even the
    optimistic estimate falls short -- never the other way round.
    """
    estimates: dict[str, int] = {}
    for timeframe in TIMEFRAMES:
        if timeframe == "1d":
            bars = len(days)
        else:
            buckets = SESSION_MINUTES // TIMEFRAME_MINUTES[timeframe]
            bars = sum(min(int(row[1]), buckets) for row in days)
        usable = max(0, bars - WINDOW_SIZE - HORIZON_BARS[timeframe])
        estimates[f"train_windows_{timeframe}"] = int(usable * TRAIN_SHARE)
    return estimates


def load_tables(tables: str) -> list[str]:
    if tables:
        return [name.strip() for name in tables.split(",") if name.strip()]
    connection = connect()
    try:
        cursor = connection.cursor()
        # Same join the trainer uses: only companies that actually have a price
        # table. Listing from `company` alone would queue hundreds of symbols
        # with no data, every one of them failing identically.
        cursor.execute("""
            SELECT t.table_name
            FROM company AS c
            INNER JOIN information_schema.tables AS t
                ON t.table_schema = DATABASE()
               AND (UPPER(t.table_name) = UPPER(c.symbol)
                 OR UPPER(t.table_name) = CONCAT(UPPER(c.symbol), '_MINUTE'))
               AND t.table_type = 'BASE TABLE'
            WHERE c.symbol IS NOT NULL AND c.symbol <> ''
            ORDER BY c.company_id
        """)
        return [str(row[0]).strip() for row in cursor.fetchall()]
    finally:
        connection.close()


FIELDS = ["table", "status", "first_day", "last_day", "trading_days", "rows_total",
          "median_bars_per_day", "session_coverage_pct", "median_daily_value",
          "zero_volume_pct"] + [f"train_windows_{frame}" for frame in TIMEFRAMES]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", default="",
                        help="Comma-separated tables. Omit to scan every company.")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV destination; defaults to ./liquidity.csv in the "
                             "repository")
    parser.add_argument("--jobs", type=int, default=8,
                        help="Parallel connections. The work is database-bound, so "
                             "several at once is a large speedup; too many will "
                             "simply queue inside MySQL.")
    parser.add_argument("--min-train-windows", type=int, default=5000,
                        help="Only used for the summary counts printed at the end. "
                             "It does not filter the CSV -- every symbol is always "
                             "written, so the threshold can be revisited without "
                             "re-running the scan.")
    args = parser.parse_args()

    # Fill in anything the shell did not already provide. Inside the container
    # this is a no-op -- run_docker passes every setting through -e, so they are
    # all present and none is overwritten. Natively it is the difference between
    # working and reporting a missing setting that is sitting in a file two
    # directories away.
    loaded = apply_env_file()
    if loaded:
        print(describe_source(loaded))

    # Reported here rather than inside connect(), which runs once per worker
    # thread and would repeat the same notice eight times.
    require("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_DATABASE",
            "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    host, note = database_host()
    if note:
        print(note)
    print(f"database: {os.environ['BRANCH_A_MYSQL_DATABASE']} on {host}:"
          f"{os.environ.get('BRANCH_A_MYSQL_PORT', '3306')}")

    # Deliberately NOT the artifacts folder.
    #
    # Everything under artifacts is produced by, and consumed by, the Linux and
    # Docker halves of this project -- TFRecords, checkpoints, models -- and it
    # lives on the Linux filesystem for speed. This CSV is neither: it is a few
    # hundred rows, it is read on Windows in a spreadsheet, and it is the input
    # to a threshold decision made by a person. Putting it in the repository
    # keeps it next to the code that produced it and reachable from either side
    # without translating a path.
    #
    # Resolved BEFORE the scan, not after, so an unwritable destination costs a
    # message rather than several minutes of database work followed by a message.
    try:
        output = writable_output("liquidity.csv", args.output or Path("liquidity.csv"))
    except NotADirectoryError as error:
        print(f"cannot write the scan output:\n\n{error}", file=sys.stderr)
        return 2

    tables = load_tables(args.tables)
    print(f"scanning {len(tables)} tables with {args.jobs} connections ...")
    started = datetime.now()

    rows: list[dict] = []
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(scan_table, table): table for table in tables}
        for done, future in enumerate(as_completed(futures), start=1):
            table = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001 - one bad table must not end the scan
                failures.append((table, f"{type(error).__name__}: {error}"))
                rows.append({"table": table, "status": "error", "trading_days": 0,
                             "rows_total": 0})
            if done % 50 == 0 or done == len(tables):
                print(f"  {done}/{len(tables)}", flush=True)

    rows.sort(key=lambda row: row.get("median_daily_value") or 0, reverse=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    elapsed = (datetime.now() - started).total_seconds()
    print(f"\nwrote {output}  ({len(rows)} symbols in {elapsed:.0f}s)")
    summarise(rows, args.min_train_windows)
    if failures:
        print(f"\n{len(failures)} table(s) could not be scanned:")
        for table, message in failures[:10]:
            print(f"  {table}: {message}")
    return 0


def summarise(rows: list[dict], floor: int) -> None:
    """How many symbols survive at each timeframe, and where the middle sits.

    The point of printing this rather than only writing the CSV is that the
    threshold decision happens here, in front of a person. The numbers below are
    the whole input to it.
    """
    usable = [row for row in rows if row.get("status") == "ok"]
    if not usable:
        print("no scannable tables")
        return

    print(f"\nsymbols scanned: {len(usable)}")
    coverage = sorted(row["session_coverage_pct"] for row in usable)
    value = sorted(row["median_daily_value"] for row in usable)
    print(f"\n  session coverage %   min {coverage[0]:.1f}   "
          f"median {statistics.median(coverage):.1f}   max {coverage[-1]:.1f}")
    print(f"  median daily value   min {value[0]:,.0f}   "
          f"median {statistics.median(value):,.0f}   max {value[-1]:,.0f}")

    print(f"\n  symbols with at least {floor:,} estimated TRAIN windows:")
    print(f"    {'timeframe':<12}{'passing':>9}{'failing':>9}   share")
    for timeframe in TIMEFRAMES:
        key = f"train_windows_{timeframe}"
        passing = sum(1 for row in usable if row.get(key, 0) >= floor)
        failing = len(usable) - passing
        print(f"    {timeframe:<12}{passing:>9}{failing:>9}   "
              f"{100.0 * passing / len(usable):5.1f}%")

    print("\n  These are UPPER BOUNDS -- the real counts after purged splitting "
          "will be lower.\n  A symbol failing here cannot possibly pass after "
          "building, so rejecting on\n  this number is safe; accepting on it is not.")


if __name__ == "__main__":
    sys.exit(main())
