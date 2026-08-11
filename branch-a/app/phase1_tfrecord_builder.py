"""Phase 1 dataset builder: multi-channel GAF, tactical features, pattern flags.

Writes to its own artifact folder and never touches the existing datasets. The
resume mechanism is deliberately identical to
`resumable_contextual_tfrecord_builder`: chunked work, `.partial` files promoted
by `os.replace`, and a `build-state.json` whose config fingerprint refuses to
mix records built under different settings into one folder.

What changed from the contextual builder, and why:

* horizon comes from the TIMEFRAME rather than a flag, so 3m and 1d are no
  longer labelled on the same one-bar assumption
* the threshold is volatility-scaled per bar instead of a flat 0.1%
* six GAF channels instead of two
* a 26-value tactical vector and a rule-based pattern flag ride alongside
* every label records the numbers that produced it, so it can be audited
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import mysql.connector
import numpy as np
import pandas as pd
import tensorflow as tf

from .contextual_tfrecord_builder import CompanyContext, bytes_feature, ints_feature, load_company_context
from .tactical_features import (
    CLASS_NAMES, GAF_CHANNEL_NAMES, PATTERN_NAMES, SEQUENCE_CHANNEL_NAMES,
    TACTICAL_FEATURE_NAMES, horizon_for, multi_channel_gaf, pattern_flag,
    series_indicators, sigma_series, slice_indicators, tactical_features,
    volatility_label, window_sequence,
)
from .tfrecord_builder import load_ohlcv, raw_window_hash, resample_ohlcv, split_for_index

GAF_CHANNELS = len(GAF_CHANNEL_NAMES)
FEATURE_COUNT = len(TACTICAL_FEATURE_NAMES)
SEQUENCE_CHANNELS = len(SEQUENCE_CHANNEL_NAMES)


def floats_feature(values) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(v) for v in values]))


TRAIN_END = 0.70
VALIDATION_END = 0.85


def purged_split(index: int, total: int, window_size: int, horizon: int,
                 embargo_fraction: float = 0.01) -> str | None:
    """Chronological split with purging and an embargo. None means DROP.

    The problem this fixes, concretely. Windows are built with stride 1, so
    window i and window i+1 share 59 of 60 bars. A plain chronological cut at
    70% therefore puts near-identical windows on both sides of the boundary.
    Worse, window i is labelled from bar i + window_size - 1 + horizon, so the
    last (window_size + horizon) training windows are labelled using bars that
    belong to validation. The model is scored on data it partly trained on, and
    every metric is optimistic by an unknown amount.

    Purging drops any window whose INPUT BARS OR LABEL BAR reach past its
    split's boundary. The embargo drops a further buffer, because volatility
    clusters -- bars either side of a cut are correlated even when they do not
    literally overlap, so adjacency alone leaks information.

    Cost: roughly 2 x (window_size + horizon + embargo) windows per boundary,
    about 250 of 37,000 at 15m. Under 1% of the data to make the remainder
    trustworthy.

    Reference: Lopez de Prado, Advances in Financial Machine Learning, ch. 7.
    """
    train_end = int(total * TRAIN_END)
    validation_end = int(total * VALIDATION_END)
    embargo = max(1, int(total * embargo_fraction))
    # A window's information reaches this many indices beyond its own start.
    reach = window_size + horizon

    if index < train_end:
        # Purge training windows whose label bar lands in validation.
        return None if index + reach > train_end else "train"
    if index < validation_end:
        # Embargo immediately after the boundary, then purge at the far end.
        if index < train_end + embargo:
            return None
        return None if index + reach > validation_end else "validation"
    if index < validation_end + embargo:
        return None
    return "test"


def state_path(output: Path, timeframe: str, symbol: str) -> Path:
    return output / f"timeframe={timeframe}" / f"symbol={symbol.upper()}" / "build-state.json"


def read_state(path: Path, config: dict) -> set[int]:
    if not path.exists():
        return set()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("config") != config:
        raise ValueError(
            f"dataset configuration or source changed for {path.parent}; "
            "point --output at a new folder rather than mixing incompatible records"
        )
    return set(state.get("completed_chunks", []))


def write_state(path: Path, config: dict, completed: set[int], stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = {"config": config, "completed_chunks": sorted(completed), "stats": stats}
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def build_example(image: np.ndarray, features: np.ndarray, sequence: np.ndarray,
                  label: int, rule, pattern, context: CompanyContext,
                  window_end: pd.Timestamp, timeframe: str, symbol: str) -> bytes:
    return tf.train.Example(features=tf.train.Features(feature={
        "gaf": bytes_feature(tf.io.serialize_tensor(image.astype(np.float16)).numpy()),
        "tactical": floats_feature(features),
        # Flattened (window_size, 5); reshaped on read. ~1.2 KB against the
        # GAF's 43 KB, so storing it costs almost nothing.
        "sequence": floats_feature(sequence.reshape(-1)),
        "label": ints_feature([label]),
        "pattern": ints_feature([pattern.flag]),
        # Kept per record so a questionable label can be re-derived from the
        # exact numbers that produced it, rather than re-run from scratch.
        "forward_return": floats_feature([rule.forward_return]),
        "label_band": floats_feature([rule.band]),
        "sigma_per_bar": floats_feature([rule.sigma_per_bar]),
        "horizon_bars": ints_feature([rule.horizon]),
        "symbol_id": ints_feature([context.symbol_id]),
        "exchange_id": ints_feature([context.exchange_id]),
        "sector_id": ints_feature([context.sector_id]),
        "industry_id": ints_feature([context.industry_id]),
        "subindustry_id": ints_feature([context.subindustry_id]),
        "asset_type_id": ints_feature([context.asset_type_id]),
        "market_cap_bucket": ints_feature([context.market_cap_bucket]),
        "index_ids": ints_feature(context.index_ids_on(window_end)),
        "window_end_unix": ints_feature([int(window_end.timestamp())]),
        "symbol": bytes_feature(symbol.upper().encode()),
        "timeframe": bytes_feature(timeframe.encode()),
    })).SerializeToString()


def build_timeframe(frame: pd.DataFrame, symbol: str, context: CompanyContext, timeframe: str,
                    output: Path, window_size: int, k: float, cost_floor: float,
                    sigma_period: int, chunk_size: int, market: pd.DataFrame | None,
                    max_rows: int = 0) -> dict:
    horizon = horizon_for(timeframe)
    bars = resample_ohlcv(frame, timeframe)
    final_start = len(bars) - window_size - horizon
    if final_start < 0:
        # Not an error: coarse timeframes legitimately have few bars until
        # enough trading days accumulate. 1d needs window_size + horizon DAYS,
        # so 63 sessions -- roughly three months of history.
        return {"symbol": symbol, "timeframe": timeframe, "written": 0,
                "reason": f"needs {window_size + horizon} bars, has {len(bars)}",
                "hint": f"collect more history, or lower --window-size for {timeframe}"}

    total = final_start + 1
    config = {
        "symbol": symbol.upper(), "timeframe": timeframe, "window_size": window_size,
        "horizon_bars": horizon, "k": k, "cost_floor": cost_floor,
        "sigma_period": sigma_period, "chunk_size": chunk_size,
        # Recorded explicitly, not just implied by source_rows: a resumed build
        # with a different --max-rows must be refused, not silently blended.
        "max_rows": max_rows,
        "gaf_channels": GAF_CHANNELS, "feature_count": FEATURE_COUNT,
        "sequence_channels": SEQUENCE_CHANNELS,
        "source_rows": len(bars), "source_last_timestamp": str(bars["timestamp"].iloc[-1]),
        # v2 adds the raw sequence for the HCLA recurrent stream. The version is
        # in the fingerprint so a v1 folder refuses to resume as v2 rather than
        # producing shards the reader cannot parse.
        # v3 changes SPLIT SEMANTICS (purge + embargo), so a v2 folder must not
        # be resumed as v3 -- the two would disagree about which windows belong
        # to which split, which is exactly the leak this version removes.
        "schema": "phase1-v3",
        "purge": "boundary purge + 1% embargo",
    }
    manifest = state_path(output, timeframe, symbol)
    completed = read_state(manifest, config)

    ohlcv = bars[["open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float32)
    closes = bars["close"].to_numpy(dtype=np.float64)
    timestamps = pd.to_datetime(bars["timestamp"])
    sigmas = sigma_series(bars, sigma_period)
    # Once for the whole timeframe rather than per window. Previously RSI alone
    # was recomputed three times for every window; on a full-history table that
    # is hours of pure Python looping with nothing printed, which is
    # indistinguishable from a hang.
    indicators = series_indicators(bars)
    intraday = timeframe != "1d"

    # Market series aligned to this symbol's bars, for relative-strength. Absent
    # index data simply yields zeros rather than failing the build -- the
    # feature is informative when present, not required.
    market_close = None
    if market is not None and not market.empty:
        market_bars = resample_ohlcv(market, timeframe)
        if not market_bars.empty:
            market_close = (market_bars.set_index("timestamp")["close"]
                            .reindex(timestamps, method="ffill"))

    # Replay hashes for chunks already committed, so resuming cannot re-emit a
    # window that an earlier run already wrote.
    seen: set[bytes] = set()
    for chunk in completed:
        for start in range(chunk * chunk_size, min((chunk + 1) * chunk_size, total)):
            seen.add(raw_window_hash(ohlcv[start:start + window_size]))

    written = duplicates = skipped = purged = 0
    labels = Counter()
    patterns = Counter()
    per_split = Counter()

    chunk_count = (total + chunk_size - 1) // chunk_size
    started_at = time.monotonic()
    # Announce the size of the job up front. Without this a large table looks
    # frozen for minutes before the first chunk commits.
    print(f"  {symbol} {timeframe}: {total} windows in {chunk_count} chunks "
          f"({len(completed)} already done)", flush=True)

    for chunk in range(chunk_count):
        if chunk in completed:
            skipped += 1
            continue
        lower, upper = chunk * chunk_size, min((chunk + 1) * chunk_size, total)
        writers: dict[str, tuple[Path, tf.io.TFRecordWriter]] = {}
        try:
            for start in range(lower, upper):
                end = start + window_size
                digest = raw_window_hash(ohlcv[start:end])
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)

                window = bars.iloc[start:end]
                market_window = market_close.iloc[start:end] if market_close is not None else None
                window_indicators = slice_indicators(indicators, start, end)

                label, rule = volatility_label(
                    closes[end - 1], closes[end - 1 + horizon],
                    float(sigmas[end - 1]), horizon, k, cost_floor,
                )
                pattern = pattern_flag(window, indicators=window_indicators)
                image = multi_channel_gaf(window, indicators=window_indicators)
                features = tactical_features(window, market_window, intraday,
                                             indicators=window_indicators)
                sequence = window_sequence(window)

                split = purged_split(start, total, window_size, horizon)
                if split is None:
                    purged += 1
                    continue
                if split not in writers:
                    destination = manifest.parent / f"split={split}" / f"chunk-{chunk:05d}.tfrecord.gz"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    partial = destination.with_suffix(destination.suffix + ".partial")
                    writers[split] = (destination, tf.io.TFRecordWriter(str(partial), options="GZIP"))

                writers[split][1].write(build_example(
                    image, features, sequence, label, rule, pattern, context,
                    timestamps.iloc[end - 1], timeframe, symbol,
                ))
                written += 1
                labels[CLASS_NAMES[label]] += 1
                patterns[PATTERN_NAMES[pattern.flag]] += 1
                per_split[split] += 1
        finally:
            # Promote only fully written shards. A crash mid-chunk leaves a
            # .partial that the next run overwrites, so a shard is never half
            # visible to training.
            for destination, writer in writers.values():
                writer.close()
                partial = destination.with_suffix(destination.suffix + ".partial")
                if partial.exists():
                    os.replace(partial, destination)

        completed.add(chunk)
        write_state(manifest, config, completed,
                    {"written": written, "labels": dict(labels), "patterns": dict(patterns)})

        elapsed = time.monotonic() - started_at
        done = chunk + 1 - skipped
        rate = written / elapsed if elapsed > 0 else 0.0
        remaining = (chunk_count - chunk - 1) * chunk_size / rate if rate > 0 else 0.0
        print(f"    chunk {chunk + 1}/{chunk_count}  written={written}  "
              f"{rate:.0f} windows/s  ~{remaining / 60:.1f} min left", flush=True)

    return {
        "symbol": symbol, "timeframe": timeframe, "horizon_bars": horizon,
        "source_bars": len(bars), "written": written, "duplicates": duplicates,
        # Windows deliberately discarded at split boundaries. Reported so the
        # cost of removing leakage is visible rather than silent.
        "purged": purged,
        "skipped_chunks": skipped, "labels": dict(labels), "patterns": dict(patterns),
        "splits": dict(per_split),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, help="Comma-separated MySQL symbol tables")
    parser.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    parser.add_argument("--experiment", default="branch_a_phase1",
                        help="Artifact folder name; keeps runs separate")
    parser.add_argument("--output", type=Path, default=None,
                        help="Defaults to artifacts/<experiment>/tfrecords")
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--k", type=float, default=1.0,
                        help="Volatility multiple defining the neutral band")
    parser.add_argument("--cost-floor", type=float, default=0.0015,
                        help="Minimum move counted as directional, covering round-trip costs")
    parser.add_argument("--sigma-period", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--market-table", default="",
                        help="Optional index table for market-relative features, e.g. nifty50")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Keep only the latest N source OHLCV rows before resampling; "
                             "zero keeps all. Use e.g. --max-rows 100000 for a fast isolated "
                             "experiment: it bounds build time and disk while keeping the most "
                             "RECENT data, which is the regime a tactical model is judged on. "
                             "The value is part of the build fingerprint, so a folder built with "
                             "one setting cannot be resumed with another.")
    args = parser.parse_args()

    if args.max_rows < 0:
        raise SystemExit("--max-rows must be zero or a positive integer")
    output = args.output or Path("artifacts") / args.experiment / "tfrecords"
    output.mkdir(parents=True, exist_ok=True)

    market = None
    if args.market_table:
        try:
            market = load_ohlcv(args.market_table)
        except (ValueError, mysql.connector.Error) as error:
            # Degrade rather than abort: market-relative features become zero and
            # everything else still builds.
            print({"market_table": args.market_table, "status": "unavailable", "reason": str(error)})

    summaries = []
    for symbol in [item.strip() for item in args.tables.split(",") if item.strip()]:
        try:
            frame = load_ohlcv(symbol)
            context = load_company_context(symbol)
            if args.max_rows:
                frame = frame.tail(args.max_rows).reset_index(drop=True)
        except (ValueError, mysql.connector.Error) as error:
            print({"symbol": symbol.upper(), "status": "skipped", "reason": str(error)})
            continue
        for timeframe in [item.strip() for item in args.timeframes.split(",") if item.strip()]:
            summary = build_timeframe(frame, symbol, context, timeframe, output,
                                      args.window_size, args.k, args.cost_floor,
                                      args.sigma_period, args.chunk_size, market,
                                      args.max_rows)
            print(summary)
            summaries.append(summary)

    report = output.parent / "build-summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print({"summary_written_to": str(report)})


if __name__ == "__main__":
    main()
