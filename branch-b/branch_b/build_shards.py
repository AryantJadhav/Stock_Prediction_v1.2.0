"""Restart-safe shard generation for Branch B, mirroring Branch A's builder.

Branch A solves the "dataset too big for RAM" problem in two stages:
``resumable_contextual_tfrecord_builder.py`` precomputes windows into sharded
files on disk with atomic per-chunk commits, then
``resumable_contextual_training_v2.py`` streams those shards. This module is the
Branch B equivalent of the first stage, following the same conventions:

  * ``split=train|validation|test`` directory layout, chronological 70/15/15
    (identical ratios to ``tfrecord_builder.split_for_index``)
  * ``build-state.json`` holding a ``config`` fingerprint plus
    ``completed_chunks``; a changed config refuses to resume rather than
    silently mixing incompatible shards
  * atomic commits -- every shard is written to ``.partial`` and only
    ``os.replace``-d into place once complete, so an interrupted run never
    leaves a half-written shard that a later run would treat as done

What differs from Branch A, and why: Branch A serializes *finished windows*
(GAF images + label). Branch B cannot, because pytorch-forecasting's
``TimeSeriesDataSet`` performs windowing itself and needs the surrounding frame
to do it. So the unit stored here is the *prepared minute frame* -- the output
of ``prepare_minute_frame`` + ``filter_complete_sessions`` +
``attach_calendar_covariates`` -- written as Parquet. All the expensive feature
work (regime SMAs, session grouping, VIX/RBI/GDELT joins) happens once here
instead of on every epoch.

The categorical vocabulary is also scanned once here and written to
``categorical_manifest.json`` beside the shards. This mirrors Branch A's builder
owning the ``symbol_id``/``sector_id`` assignment in ``CompanyContext``, and it
is required for correctness: if the trainer refit encoders per shard, a company
could map to different embedding rows in different shards.

Example
-------
python -m branch_b.build_shards ^
    --data ..\\data\\parquet_stocks --as-of 2026-08-02 ^
    --start 2020-01-01 --end 2026-06-30 --chunk-months 3 ^
    --macro-vix-csv ..\\data\\macro\\VIX.csv --events-dir ..\\data\\events ^
    --rbi-calendar-csv ..\\data\\rbi_mpc_dates.csv ^
    --output artifacts\\shards
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .calendars import active_rbi_dates, load_rbi_dates, set_active_rbi_dates
from .config import DataConfig
from .covariates import attach_calendar_covariates, load_vix_daily
from .data import (
    DataValidationError,
    MemoryGuardError,
    ParquetMinuteReader,
    filter_complete_sessions,
    prepare_minute_frame,
)


def split_for_index(index: int, total: int) -> str:
    """Chronological split, same ratios as Branch A's ``split_for_index``."""
    ratio = index / total
    return "train" if ratio < 0.70 else "validation" if ratio < 0.85 else "test"


def month_chunks(start: date, end: date, months: int) -> list[tuple[date, date]]:
    """Inclusive date windows of roughly ``months`` each.

    pandas DateOffset (not a 30-day approximation) so month boundaries stay
    correct across a multi-year range.
    """
    if months < 1:
        raise ValueError("--chunk-months must be >= 1")
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        stop = (pd.Timestamp(cursor) + pd.DateOffset(months=months) - pd.Timedelta(days=1)).date()
        chunks.append((cursor, min(stop, end)))
        cursor = stop + timedelta(days=1)
    return chunks


def state_path(output: Path) -> Path:
    return output / "build-state.json"


def read_state(path: Path, config: dict) -> set[int]:
    if not path.exists():
        return set()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("config") != config:
        raise ValueError(
            f"dataset configuration/source changed for {path.parent}; use a new --output folder. "
            "Resuming across a config change would mix shards built under different feature "
            "definitions, which silently corrupts training."
        )
    return set(state.get("completed_chunks", []))


def write_state(path: Path, config: dict, completed_chunks: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"config": config, "completed_chunks": sorted(completed_chunks)}, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build(args: argparse.Namespace) -> dict:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data_config = DataConfig(
        Path(args.data), args.encoder_minutes, args.horizon_minutes,
        max_rows_per_materialization=args.max_rows,
        macro_vix_csv=Path(args.macro_vix_csv) if args.macro_vix_csv else None,
        events_dir=Path(args.events_dir) if args.events_dir else None,
        rbi_calendar_csv=Path(args.rbi_calendar_csv) if args.rbi_calendar_csv else None,
    )
    if data_config.rbi_calendar_csv is not None:
        set_active_rbi_dates(load_rbi_dates(data_config.rbi_calendar_csv))

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    reader = ParquetMinuteReader(data_config.parquet_path)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    chunks = month_chunks(start, end, args.chunk_months)

    # Everything that changes the meaning of a shard belongs in the fingerprint.
    # The RBI calendar is included by its dates (not just the path) because
    # editing the CSV changes the covariate values inside already-built shards.
    config = {
        "data": str(Path(args.data).resolve()),
        "symbols": sorted(symbols) if symbols else "all",
        "start": args.start, "end": args.end, "chunk_months": args.chunk_months,
        "encoder_minutes": args.encoder_minutes, "horizon_minutes": args.horizon_minutes,
        "macro_vix_csv": str(data_config.macro_vix_csv) if data_config.macro_vix_csv else None,
        "events_dir": str(data_config.events_dir) if data_config.events_dir else None,
        "rbi_dates": [d.isoformat() for d in active_rbi_dates()],
        "chunk_count": len(chunks),
    }
    manifest_state = state_path(output)
    completed = read_state(manifest_state, config)

    # Vocabulary is the builder's responsibility (see module docstring).
    vocabulary_path = output / "categorical_manifest.json"
    if not vocabulary_path.exists():
        print("[setup] Scanning global categorical vocabulary (once, all symbols)...", flush=True)
        vocabulary = reader.categorical_manifest(symbols=symbols)
        temporary = vocabulary_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(vocabulary, indent=2), encoding="utf-8")
        os.replace(temporary, vocabulary_path)
    else:
        print(f"[setup] Reusing {vocabulary_path.name}", flush=True)

    validation_report = output / "data_validation.json"
    if not validation_report.exists():
        print("[setup] Full streaming preflight (leakage/ordering guard, once)...", flush=True)
        # Same tolerance the builder will actually repair with, so the preflight
        # cannot reject a bar that prepare_minute_frame() would have fixed.
        report = reader.validate(args.as_of, symbols=symbols,
                                 ohlc_tolerance=data_config.ohlc_repair_tolerance)
        temporary = validation_report.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(temporary, validation_report)
        print(f"[setup] {report['rows']:,} rows / {report['companies']} companies, "
              f"{report['min_date']} .. {report['max_date']}", flush=True)

    vix_daily = load_vix_daily(data_config.macro_vix_csv)
    written_rows = skipped = empty = 0
    per_split: dict[str, int] = {"train": 0, "validation": 0, "test": 0}

    for index, (chunk_start, chunk_end) in enumerate(chunks):
        if index in completed:
            skipped += 1
            continue
        split = split_for_index(index, len(chunks))
        print(f"[{index + 1}/{len(chunks)}] {chunk_start}..{chunk_end} -> split={split}", flush=True)
        try:
            raw = reader.read_period(chunk_start.isoformat(),
                                     (chunk_end + timedelta(days=1)).isoformat(),
                                     data_config.max_rows_per_materialization, symbols=symbols)
        except MemoryGuardError as error:
            raise MemoryGuardError(
                f"{error}\nLower --chunk-months (currently {args.chunk_months}) so each shard fits."
            ) from error
        if raw.empty:
            print("      no rows (holidays / gap) -- committing as empty", flush=True)
            empty += 1
            completed.add(index)
            write_state(manifest_state, config, completed)
            continue
        try:
            prepared = filter_complete_sessions(prepare_minute_frame(raw, data_config), data_config)
        except DataValidationError as error:
            # A chunk with no full-length session is legitimate (e.g. a holiday-heavy
            # window), not a reason to abort a multi-hour build.
            print(f"      skipped: {error}", flush=True)
            empty += 1
            completed.add(index)
            write_state(manifest_state, config, completed)
            continue
        prepared, coverage = attach_calendar_covariates(prepared, vix_daily, data_config.events_dir)

        destination = output / f"split={split}" / f"chunk-{index:05d}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        prepared.to_parquet(partial, index=False, compression="zstd")
        os.replace(partial, destination)  # atomic: a shard exists only when complete

        written_rows += len(prepared)
        per_split[split] += len(prepared)
        completed.add(index)
        write_state(manifest_state, config, completed)
        print(f"      {len(prepared):,} rows, GDELT coverage "
              f"{coverage['symbols_with_event_data']}/{coverage['symbols_total']} symbols", flush=True)

    summary = {"output": str(output), "chunks": len(chunks), "written_rows": written_rows,
               "rows_by_split": per_split, "skipped_existing": skipped, "empty_chunks": empty}
    (output / "build-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--symbols", default=None, help="Comma-separated tickers; omit for all")
    parser.add_argument("--chunk-months", type=int, default=3,
                        help="Months per shard. Lower it if a chunk exceeds --max-rows or RAM.")
    parser.add_argument("--output", default="artifacts/shards")
    parser.add_argument("--encoder-minutes", type=int, default=240)
    parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--max-rows", type=int, default=8_000_000)
    parser.add_argument("--macro-vix-csv", default=None)
    parser.add_argument("--events-dir", default=None)
    parser.add_argument("--rbi-calendar-csv", default=None)
    print(json.dumps(build(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
