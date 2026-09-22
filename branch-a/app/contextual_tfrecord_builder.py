"""Context-aware Branch A TFRecord builder.

Each record has a GAF image plus static company context. Index memberships are
resolved at the record's bar date, avoiding present-day constituent leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import mysql.connector
import numpy as np
import pandas as pd
import tensorflow as tf

from .features import direction_label, gaf_channels
from .tfrecord_builder import ShardedWriter, load_ohlcv, purged_split, raw_window_hash, resample_ohlcv

MAX_INDEX_MEMBERSHIPS = 12


def stable_id(value: str, buckets: int = 8191) -> int:
    """Deterministic non-zero category identifier; never use Python's hash()."""
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big") % buckets + 1


def cap_bucket(market_cap: int | None) -> int:
    if not market_cap or market_cap <= 0:
        return 0
    if market_cap < 50_000_000_000:
        return 1
    if market_cap < 200_000_000_000:
        return 2
    if market_cap < 1_000_000_000_000:
        return 3
    return 4


@dataclass(frozen=True)
class CompanyContext:
    symbol_id: int
    exchange_id: int
    sector_id: int
    industry_id: int
    subindustry_id: int
    asset_type_id: int
    market_cap_bucket: int
    memberships: tuple[tuple[int, pd.Timestamp, pd.Timestamp | None], ...]

    def index_ids_on(self, timestamp: pd.Timestamp) -> list[int]:
        day = timestamp.normalize()
        valid = [index_id for index_id, start, end in self.memberships if start <= day and (end is None or day <= end)]
        return (valid[:MAX_INDEX_MEMBERSHIPS] + [0] * MAX_INDEX_MEMBERSHIPS)[:MAX_INDEX_MEMBERSHIPS]


def load_company_context(symbol: str) -> CompanyContext:
    required = ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_DATABASE", "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing MySQL configuration: {', '.join(missing)}")
    connection = mysql.connector.connect(
        host=os.environ["BRANCH_A_MYSQL_HOST"], port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=os.environ["BRANCH_A_MYSQL_DATABASE"], user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"], connection_timeout=15,
    )
    try:
        cursor = connection.cursor(dictionary=True)
        clean_sym = symbol.replace("_MINUTE", "").replace("_minute", "")
        cursor.execute("SELECT company_id, symbol, exchange, sector, industry, sub_industry, market_cap FROM company WHERE UPPER(symbol) = UPPER(%s)", (clean_sym,))
        company = cursor.fetchone()
        if not company:
            raise ValueError(f"no company metadata found for symbol {symbol}")
        cursor.execute("SELECT index_id, from_date, to_date FROM company_index WHERE company_id = %s ORDER BY index_id, from_date", (company["company_id"],))
        memberships = tuple((int(row["index_id"]), pd.Timestamp(row["from_date"]), pd.Timestamp(row["to_date"]) if row["to_date"] else None) for row in cursor.fetchall())
    finally:
        connection.close()
    category = lambda field: stable_id(str(company.get(field) or "UNKNOWN"))
    return CompanyContext(
        symbol_id=stable_id(str(company["symbol"]).upper()), exchange_id=category("exchange"), sector_id=category("sector"),
        industry_id=category("industry"), subindustry_id=category("sub_industry"), asset_type_id=stable_id("EQUITY"),
        market_cap_bucket=cap_bucket(company.get("market_cap")), memberships=memberships,
    )


def bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def ints_feature(values: list[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def write_timeframe(frame: pd.DataFrame, symbol: str, context: CompanyContext, timeframe: str, output: Path, window_size: int, horizon_bars: int, threshold: float, shard_size: int) -> dict:
    bars = resample_ohlcv(frame, timeframe)
    if len(bars) < window_size + horizon_bars:
        return {"symbol": symbol, "timeframe": timeframe, "written": 0, "duplicates": 0}
    writers = {split: ShardedWriter(output / f"timeframe={timeframe}" / f"split={split}", shard_size) for split in ("train", "validation", "test")}
    ohlcv = bars[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)
    closes = bars["close"].to_numpy(dtype=np.float64)
    timestamps = pd.to_datetime(bars["timestamp"])
    seen: set[bytes] = set()
    written = duplicates = purged = 0
    final_start = len(bars) - window_size - horizon_bars
    for start in range(final_start + 1):
        end = start + window_size
        window_hash = raw_window_hash(ohlcv[start:end])
        if window_hash in seen:
            duplicates += 1
            continue
        seen.add(window_hash)

        # Purged split: a window whose input bars or label bar reach past its
        # split's boundary is DROPPED, not assigned. Without this the last
        # (window_size + horizon) windows of each split are labelled from the
        # next split's bars and every metric is optimistic by an unknown amount.
        split = purged_split(start, final_start + 1, window_size, horizon_bars)
        if split is None:
            purged += 1
            continue

        window_end = timestamps.iloc[end - 1]
        image = gaf_channels(closes[start:end]).astype(np.float16)
        example = tf.train.Example(features=tf.train.Features(feature={
            "gaf": bytes_feature(tf.io.serialize_tensor(image).numpy()),
            "label": ints_feature([direction_label(closes[end - 1], closes[end - 1 + horizon_bars], threshold)]),
            "symbol_id": ints_feature([context.symbol_id]), "exchange_id": ints_feature([context.exchange_id]),
            "sector_id": ints_feature([context.sector_id]), "industry_id": ints_feature([context.industry_id]),
            "subindustry_id": ints_feature([context.subindustry_id]), "asset_type_id": ints_feature([context.asset_type_id]),
            "market_cap_bucket": ints_feature([context.market_cap_bucket]), "index_ids": ints_feature(context.index_ids_on(window_end)),
            "window_end_unix": ints_feature([int(window_end.timestamp())]),
        }))
        writers[split].write(example.SerializeToString())
        written += 1
    for writer in writers.values():
        writer.close()
    return {"symbol": symbol, "timeframe": timeframe, "written": written,
            "duplicates": duplicates, "purged": purged}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", required=True)
    parser.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    parser.add_argument("--output", type=Path, default=Path("artifacts/tfrecords-contextual"))
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--horizon-bars", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--shard-size", type=int, default=10_000)
    args = parser.parse_args()
    for symbol in [item.strip() for item in args.tables.split(",") if item.strip()]:
        frame, context = load_ohlcv(symbol), load_company_context(symbol)
        for timeframe in [item.strip() for item in args.timeframes.split(",") if item.strip()]:
            print(write_timeframe(frame, symbol, context, timeframe, args.output, args.window_size, args.horizon_bars, args.threshold, args.shard_size))


if __name__ == "__main__":
    main()
