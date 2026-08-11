"""Estimate the cost of a full Branch A build before any of it is written.

Exists because the dataset is image-based: every record carries a 6-channel
60x60 float16 GAF, roughly 43 KB raw and ~25 KB after gzip. That is fine for one
symbol and catastrophic for five hundred -- the difference between a 9 GB
experiment and a multi-petabyte one is a single command-line argument, and
nothing about the build command makes that visible until the disk fills.

Reports, per symbol and timeframe: source bars available, windows that would be
produced, and estimated compressed size. Writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mysql.connector

from .tactical_features import GAF_CHANNEL_NAMES, TACTICAL_FEATURE_NAMES, horizon_for

# 6 channels x 60 x 60 x 2 bytes (float16), plus the tactical vector and the
# integer context fields. The gzip ratio is measured from real shards: GAF
# images are smooth, so they compress to roughly 55%.
GAF_BYTES = len(GAF_CHANNEL_NAMES) * 60 * 60 * 2
RECORD_BYTES = GAF_BYTES + len(TACTICAL_FEATURE_NAMES) * 4 + 120
COMPRESSION = 0.55

# Bars per source minute-bar for each timeframe. 1d assumes a 375-minute NSE
# session.
BARS_PER_MINUTE = {"3m": 1 / 3, "5m": 1 / 5, "15m": 1 / 15, "45m": 1 / 45,
                   "1h": 1 / 60, "1d": 1 / 375}


def connect():
    required = ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_DATABASE",
                "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit("missing MySQL configuration: " + ", ".join(missing))
    return mysql.connector.connect(
        host=os.environ["BRANCH_A_MYSQL_HOST"],
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=os.environ["BRANCH_A_MYSQL_DATABASE"],
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=15,
    )


def list_symbols(connection, limit: int = 0) -> list[str]:
    """Symbols that have a price table, from the company table."""
    cursor = connection.cursor()
    cursor.execute("SELECT symbol FROM company ORDER BY symbol")
    symbols = [str(row[0]) for row in cursor.fetchall()]
    return symbols[:limit] if limit else symbols


def table_for(symbol: str) -> str:
    return "".join(character for character in symbol.lower().replace("&", "")
                   if character.isalnum() or character == "_")


def row_count(connection, symbol: str, since: str | None) -> int:
    table = table_for(symbol)
    cursor = connection.cursor()
    try:
        if since:
            cursor.execute(f"SELECT COUNT(*) FROM `{table}` WHERE `date` >= %s", (since,))
        else:
            cursor.execute(f"SELECT COUNT(*) FROM `{table}`")
        return int(cursor.fetchone()[0])
    except mysql.connector.Error:
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="", help="Comma-separated; blank means all")
    parser.add_argument("--limit", type=int, default=0, help="Cap the symbol count")
    parser.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    parser.add_argument("--since", default="", help="Earliest date, e.g. 2020-01-01")
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    timeframes = [item.strip() for item in args.timeframes.split(",") if item.strip()]
    connection = connect()
    try:
        symbols = ([item.strip() for item in args.symbols.split(",") if item.strip()]
                   if args.symbols else list_symbols(connection, args.limit))
        rows = []
        total_windows = total_bytes = 0
        for symbol in symbols:
            minutes = row_count(connection, symbol, args.since or None)
            if minutes == 0:
                rows.append({"symbol": symbol, "minute_bars": 0, "note": "no table or no rows"})
                continue
            for timeframe in timeframes:
                bars = int(minutes * BARS_PER_MINUTE[timeframe])
                windows = max(0, bars - args.window_size - horizon_for(timeframe) + 1)
                size = int(windows * RECORD_BYTES * COMPRESSION)
                total_windows += windows
                total_bytes += size
                rows.append({"symbol": symbol, "timeframe": timeframe,
                             "minute_bars": minutes, "bars": bars, "windows": windows,
                             "estimated_bytes": size})
    finally:
        connection.close()

    gigabytes = total_bytes / 1024 ** 3
    summary = {
        "symbols": len(symbols),
        "timeframes": timeframes,
        "since": args.since or "all history",
        "total_windows": total_windows,
        "estimated_gib": round(gigabytes, 1),
        "bytes_per_record": RECORD_BYTES,
        "assumed_gzip_ratio": COMPRESSION,
        "detail": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"symbols          {len(symbols)}")
    print(f"timeframes       {', '.join(timeframes)}")
    print(f"history          {args.since or 'all'}")
    print(f"total windows    {total_windows:,}")
    print(f"estimated size   {gigabytes:,.1f} GiB")
    # Free space on the target filesystem, so the comparison is concrete rather
    # than left to the reader.
    try:
        usage = os.statvfs(".")
        free = usage.f_bavail * usage.f_frsize / 1024 ** 3
        print(f"free space here  {free:,.1f} GiB")
        if gigabytes > free * 0.9:
            print("\n  WILL NOT FIT. Reduce --symbols, --timeframes, or shorten --since.")
    except Exception:
        pass


if __name__ == "__main__":
    main()
