"""MySQL OHLCV to deduplicated GAF TFRecord dataset builder."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from pathlib import Path

import mysql.connector
import numpy as np
import pandas as pd
import tensorflow as tf

from .duplicate_bars import resolve_duplicate_bars
from .splits import TRAIN_END, VALIDATION_END, purged_split, split_for_index
from .features import direction_label, gaf_channels

TABLE_NAME = re.compile(r"^[A-Za-z0-9_]{1,64}$")
TIMEFRAMES = {"3m": 3, "5m": 5, "15m": 15, "45m": 45, "1h": 60, "1d": None}


def load_ohlcv(table: str) -> pd.DataFrame:
    if not TABLE_NAME.fullmatch(table):
        raise ValueError("mysql table must contain only letters, digits, or underscores")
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
        cursor = connection.cursor()
        cursor.execute(f"SHOW COLUMNS FROM `{table}`")
        columns = {str(row[0]).lower(): str(row[0]) for row in cursor.fetchall()}
        aliases = {
            "timestamp": ("record_date", "date"),
            "open": ("open_price", "open"),
            "high": ("high_price", "high"),
            "low": ("low_price", "low"),
            "close": ("close_price", "close"),
            "volume": ("volume",),
        }
        selected: dict[str, str] = {}
        for logical_name, candidates in aliases.items():
            column = next((columns[candidate] for candidate in candidates if candidate in columns), None)
            if column is None:
                raise ValueError(f"{table} is missing a supported {logical_name} column; expected one of: {', '.join(candidates)}")
            selected[logical_name] = column
        query = (
            f"SELECT `{selected['timestamp']}` AS timestamp, `{selected['open']}` AS open, "
            f"`{selected['high']}` AS high, `{selected['low']}` AS low, `{selected['close']}` AS close, "
            f"`{selected['volume']}` AS volume FROM `{table}` "
            f"WHERE `{selected['timestamp']}` IS NOT NULL AND `{selected['open']}` > 0 "
            f"AND `{selected['high']}` > 0 AND `{selected['low']}` > 0 AND `{selected['close']}` > 0 "
            f"ORDER BY `{selected['timestamp']}` ASC"
        )
        frame = pd.read_sql(query, connection)
    finally:
        connection.close()
    return validate_ohlcv(frame)


def validate_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"OHLCV data requires: {', '.join(sorted(required))}")
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    result = result.sort_values("timestamp", kind="stable").reset_index(drop=True)

    # Duplicate timestamps happen when a symbol's history was ingested more
    # than once -- e.g. a re-run of historical backfill that overlapped a
    # previous load, with no unique key on the date column to stop it at the
    # database level. This is not rare: on a multi-year, minute-resolution
    # table it is common enough that raising here silently discarded the
    # ENTIRE company (all six timeframes) rather than the handful of
    # offending bars, which is why well-covered blue chips -- more ingestion
    # runs over more years -- were disappearing from training while thinly
    # covered small caps sailed through. Keep the first occurrence of each
    # timestamp (stable sort above preserves original row order) and drop the
    # rest, rather than failing the whole table over it.
    duplicate_count = int(result["timestamp"].duplicated().sum())
    if duplicate_count:
        # NOT keep="first". The two copies of a duplicated session carry
        # DIFFERENT prices -- one is split/bonus adjusted, the other is not --
        # and Branch B measured that ~37% of cases need the LOWER-priced copy.
        # Keeping the first arbitrarily injects a price discontinuity that never
        # happened, which is especially damaging here: GAF windows are
        # normalised by their own min and max, so one spurious jump sets the
        # scale for its entire window. resolve_duplicate_bars picks the copy
        # that joins the surrounding sessions continuously.
        result, report = resolve_duplicate_bars(result)
        print(f"  resolved {duplicate_count} duplicate-timestamp rows across "
              f"{report['duplicate_sessions']} session(s) "
              f"(dropped {report['rows_dropped']}, by {report.get('resolved_by', {})})",
              flush=True)
        remaining = int(result["timestamp"].duplicated().sum())
        if remaining:
            # A session with no neighbour on either side cannot be judged and
            # falls through the rules above. Say so rather than leave repeated
            # timestamps to corrupt window construction silently.
            print(f"  warning: {remaining} duplicate timestamps could not be "
                  f"resolved; dropping the later copies", flush=True)
            result = result.drop_duplicates(subset="timestamp", keep="first")
        result = result.reset_index(drop=True)

    if result.empty:
        raise ValueError("OHLCV data is empty")
    if (result[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    return result


def resample_ohlcv(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample only within trading days, anchored to the 09:15 NSE open."""
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    data = validate_ohlcv(frame).set_index("timestamp")
    rule = "1D" if timeframe == "1d" else f"{TIMEFRAMES[timeframe]}min"
    groups: list[pd.DataFrame] = []
    for _, day in data.groupby(data.index.normalize()):
        aggregation = day.resample(rule, origin="start_day", offset="9h15min", label="left", closed="left").agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"), candles=("close", "count"),
        )
        expected = len(day) if timeframe == "1d" else TIMEFRAMES[timeframe]
        groups.append(aggregation[aggregation["candles"] == expected].drop(columns="candles"))
    return pd.concat(groups).dropna().reset_index(names="timestamp") if groups else pd.DataFrame()


def bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def int_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def float_feature(value: float) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


class ShardedWriter:
    def __init__(self, directory: Path, examples_per_shard: int) -> None:
        self.directory, self.examples_per_shard = directory, examples_per_shard
        self.directory.mkdir(parents=True, exist_ok=True)
        self.writer: tf.io.TFRecordWriter | None = None
        self.count = 0
        self.shard = 0

    def write(self, serialized: bytes) -> None:
        if self.writer is None or self.count % self.examples_per_shard == 0:
            if self.writer:
                self.writer.close()
            path = self.directory / f"part-{self.shard:05d}.tfrecord.gz"
            self.writer = tf.io.TFRecordWriter(str(path), options="GZIP")
            self.shard += 1
        self.writer.write(serialized)
        self.count += 1

    def close(self) -> None:
        if self.writer:
            self.writer.close()


def raw_window_hash(window: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(window).tobytes(), digest_size=16).digest()


def write_timeframe(frame: pd.DataFrame, symbol: str, timeframe: str, output: Path, window_size: int, horizon_bars: int, threshold: float, shard_size: int) -> dict:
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
        hash_value = raw_window_hash(ohlcv[start:end])
        if hash_value in seen:
            duplicates += 1
            continue
        seen.add(hash_value)

        # DROP windows that straddle a split boundary (see purged_split).
        split = purged_split(start, final_start + 1, window_size, horizon_bars)
        if split is None:
            purged += 1
            continue

        image = gaf_channels(closes[start:end]).astype(np.float16)
        label = direction_label(closes[end - 1], closes[end - 1 + horizon_bars], threshold)
        window_end = timestamps.iloc[end - 1]
        example = tf.train.Example(features=tf.train.Features(feature={
            "gaf": bytes_feature(tf.io.serialize_tensor(image).numpy()), "label": int_feature(label),
            "future_return": float_feature(float(np.log(closes[end - 1 + horizon_bars] / closes[end - 1]))),
            "symbol": bytes_feature(symbol.upper().encode()), "timeframe": bytes_feature(timeframe.encode()),
            "window_end_unix": int_feature(int(window_end.timestamp())),
        }))
        writers[split].write(example.SerializeToString())
        written += 1
    for writer in writers.values():
        writer.close()
    return {"symbol": symbol, "timeframe": timeframe, "written": written,
            "duplicates": duplicates, "purged": purged}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", required=True, help="Comma-separated MySQL symbol tables")
    parser.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    parser.add_argument("--output", type=Path, default=Path("tfrecords"))
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--horizon-bars", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--shard-size", type=int, default=10_000)
    args = parser.parse_args()
    timeframes = [item.strip() for item in args.timeframes.split(",") if item.strip()]
    for table in [item.strip() for item in args.tables.split(",") if item.strip()]:
        frame = load_ohlcv(table)
        for timeframe in timeframes:
            print(write_timeframe(frame, table, timeframe, args.output, args.window_size, args.horizon_bars, args.threshold, args.shard_size))


if __name__ == "__main__":
    main()
