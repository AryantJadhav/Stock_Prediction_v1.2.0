"""Repair duplicated 1-minute sessions, then re-derive every timeframe.

WHY THIS IS NEEDED. Two sessions (2025-01-02 and 2026-01-02) were ingested twice
into MySQL, so the raw 1m export holds 750 duplicate timestamps for ~452 stocks.
Resampling that naively SUMS both copies: volume doubles and high/low/close come
from an arbitrary mix. Branch B hit the same defect and solved it in
`resolve_duplicate_bars()`, which is reused here rather than reimplemented --
the naive "keep the first copy" rule is wrong, because ~37% of cases need the
LOWER-priced copy (the split/bonus-adjusted one) to keep the series continuous.

Reads the already-exported 1m parquet rather than MySQL, so the repair is fast.
Only stocks that actually contain duplicates are rewritten.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "branch-b"))

# branch_b.data imports pytorch_forecasting at module level, but the function we
# need (resolve_duplicate_bars) is pure pandas. Stub the heavy deps so this
# script runs on a plain Python install -- the same approach branch-b's own test
# suite uses. Importing the real function keeps one implementation of the
# duplicate-resolution rule rather than a second copy that could drift.
import types  # noqa: E402
for _name in ("pytorch_forecasting", "pytorch_forecasting.data", "torch",
              "lightning", "lightning.pytorch", "sklearn", "sklearn.preprocessing"):
    if _name not in sys.modules:
        _stub = types.ModuleType(_name)
        _stub.__spec__ = None
        for _attr in ("TimeSeriesDataSet", "GroupNormalizer", "NaNLabelEncoder",
                      "TemporalFusionTransformer"):
            setattr(_stub, _attr, type(_attr, (), {}))
        sys.modules[_name] = _stub

from branch_b.data import resolve_duplicate_bars  # noqa: E402

TIMEFRAMES = {"3m": "3min", "5m": "5min", "15m": "15min",
              "45m": "45min", "1h": "60min", "1d": "1D"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "volume": "sum", "company_id": "first"}


def resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample within each trading date so no bar spans the overnight gap."""
    frame = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open", "close"])
            for _, g in frame.groupby(frame.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = sorted((args.data_dir / "1m").glob("*.parquet"))
    print(f"scanning {len(files)} stocks for duplicated minute bars ...", flush=True)

    affected, repaired, total_dupes = [], 0, 0
    for i, path in enumerate(files, 1):
        minute = pd.read_parquet(path)
        minute["timestamp"] = pd.to_datetime(minute["timestamp"])
        dupes = int(minute["timestamp"].duplicated().sum())
        if dupes == 0:
            continue
        affected.append((path.stem, dupes))
        total_dupes += dupes
        if args.dry_run:
            continue

        # resolve_duplicate_bars expects Branch B's column names.
        work = minute.rename(columns={"timestamp": "date"})
        cleaned, _report = resolve_duplicate_bars(work)
        cleaned = cleaned.rename(columns={"date": "timestamp"}).sort_values("timestamp")

        before, after = len(minute), len(cleaned)
        cleaned.to_parquet(path, index=False)
        for name, rule in TIMEFRAMES.items():
            out = args.data_dir / name / path.name
            resample(cleaned.copy(), rule).to_parquet(out, index=False)
        repaired += 1
        if repaired % 25 == 0:
            print(f"  [{repaired}] repaired, latest {path.stem}: {before:,} -> {after:,} bars",
                  flush=True)

    print(f"\nstocks with duplicated bars : {len(affected)}")
    print(f"total duplicate minute rows : {total_dupes:,}")
    if args.dry_run:
        print("dry run - nothing written")
        for name, n in affected[:10]:
            print(f"    {name}: {n}")
    else:
        print(f"stocks repaired + re-resampled: {repaired}")


if __name__ == "__main__":
    main()
