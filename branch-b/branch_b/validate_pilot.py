"""Per-stock integrity report for a pilot corpus, run BEFORE training.

Every check is reported for every stock. A stock that fails a CRITICAL check is
excluded and the reason is stated -- nothing is dropped silently.

Deliberately NOT a failure: a stock whose last bar is earlier than another's.
Uneven end dates are intended, so coverage is reported and never penalised.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DailyConfig
from .daily import filter_sufficient_history, prepare_daily_frame
from .train_daily import purged_splits

# Failing one of these means the stock cannot be trained on honestly.
CRITICAL = ("timestamps_valid", "chronological", "no_duplicate_timestamps",
            "ohlc_valid", "sufficient_windows", "target_non_degenerate",
            "features_finite")


def check_stock(raw: pd.DataFrame, prepared: pd.DataFrame, config: DailyConfig,
                feature_columns: list[str]) -> dict:
    dates = raw["date"]
    required = config.max_encoder_length + config.max_prediction_length
    returns = prepared["close_return"].to_numpy() if len(prepared) else np.array([])
    features = prepared[[c for c in feature_columns if c in prepared.columns]]

    ohlc_bad = int((
        (raw["high"] < raw["low"])
        | (raw["open"] > raw["high"]) | (raw["open"] < raw["low"])
        | (raw["close"] > raw["high"]) | (raw["close"] < raw["low"])
    ).sum())

    return {
        "rows_raw": int(len(raw)),
        "rows_prepared": int(len(prepared)),
        "first_date": str(dates.min())[:10] if len(raw) else None,
        "last_date": str(dates.max())[:10] if len(raw) else None,
        # --- integrity ---
        "timestamps_valid": bool(dates.notna().all()) and not bool(dates.duplicated().any()),
        "no_duplicate_timestamps": int(dates.duplicated().sum()) == 0,
        "duplicate_timestamps": int(dates.duplicated().sum()),
        "chronological": bool(dates.is_monotonic_increasing),
        "ohlc_valid": ohlc_bad == 0,
        "ohlc_violations": ohlc_bad,
        # --- trainability ---
        "sufficient_windows": int(len(prepared)) > required,
        "windows_available": max(int(len(prepared)) - required, 0),
        "required_history": int(required),
        # --- target ---
        "target_non_degenerate": bool(returns.size > 0 and np.isfinite(returns).all()
                                      and float(np.nanstd(returns)) > 0),
        "target_mean": float(np.nanmean(returns)) if returns.size else None,
        "target_std": float(np.nanstd(returns)) if returns.size else None,
        "target_min": float(np.nanmin(returns)) if returns.size else None,
        "target_max": float(np.nanmax(returns)) if returns.size else None,
        # --- features ---
        "features_finite": bool(len(features) and np.isfinite(
            features.to_numpy(dtype="float64")).all()),
        "non_finite_feature_cells": int((~np.isfinite(
            features.to_numpy(dtype="float64"))).sum()) if len(features) else 0,
        # --- cross-sectional context this stock saw ---
        "breadth_min": float(prepared["cross_section_breadth"].min()) if len(prepared) else None,
        "breadth_median": float(prepared["cross_section_breadth"].median()) if len(prepared) else None,
        "breadth_max": float(prepared["cross_section_breadth"].max()) if len(prepared) else None,
        "thin_rows": int((prepared["cross_section_breadth"]
                          < config.min_companies_for_cross_section).sum()) if len(prepared) else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Daily corpus Parquet")
    parser.add_argument("--output", type=Path, required=True, help="JSON report destination")
    parser.add_argument("--embargo-days", type=int, default=5)
    args = parser.parse_args()

    config = DailyConfig(parquet_path=args.data)
    raw = pd.read_parquet(args.data)
    prepared_all = prepare_daily_frame(raw, config)
    kept = filter_sufficient_history(prepared_all, config)

    from .daily import DAILY_OBSERVED_REALS
    train, validation, test, split_report = purged_splits(kept, config, args.embargo_days)

    membership = {}
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        for company in part["company_id"].unique():
            membership.setdefault(str(company), []).append(name)

    stocks, excluded = {}, {}
    for company, group in raw.groupby("company_id"):
        company = str(company)
        prepared = prepared_all[prepared_all["company_id"].astype(str) == company]
        record = check_stock(group.sort_values("date"), prepared, config, DAILY_OBSERVED_REALS)
        record["splits_present_in"] = membership.get(company, [])
        record["in_all_three_splits"] = len(record["splits_present_in"]) == 3
        failed = [name for name in CRITICAL if not record.get(name, False)]
        record["critical_failures"] = failed
        record["excluded"] = bool(failed)
        stocks[company] = record
        if failed:
            excluded[company] = failed

    boundaries = split_report["boundaries"]
    report = {
        "corpus": str(args.data),
        "companies": len(stocks),
        "excluded_count": len(excluded),
        "excluded": excluded,
        "split": split_report,
        # Purge and embargo are properties of the split, identical for all stocks.
        "purge": {
            "windows_lost_per_company": split_report["windows_lost_to_purge_per_company"],
            "explanation": "each split builds windows only from its own date range, "
                           "so no window can straddle a boundary",
        },
        "embargo": {
            "days": args.embargo_days,
            "train_to_validation_idx_gap": int(boundaries["validation_end_idx"] >= 0)
            and args.embargo_days,
            "date_gaps": {
                "train_end": split_report["date_ranges"]["train"][1],
                "validation_start": split_report["date_ranges"]["validation"][0],
                "validation_end": split_report["date_ranges"]["validation"][1],
                "test_start": split_report["date_ranges"]["test"][0],
            },
        },
        "stocks": stocks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"PILOT VALIDATION  --  {len(stocks)} stocks")
    print("=" * 70)
    print(f"  excluded (critical failure): {len(excluded)}")
    for company, failures in excluded.items():
        print(f"      {company}: {', '.join(failures)}")
    print(f"  present in all three splits: "
          f"{sum(1 for r in stocks.values() if r['in_all_three_splits'])}")
    print()
    print(f"  split rows      : {json.dumps(split_report['rows'])}")
    print(f"  train    range  : {split_report['date_ranges']['train']}")
    print(f"  validation range: {split_report['date_ranges']['validation']}")
    print(f"  test     range  : {split_report['date_ranges']['test']}")
    print(f"  embargo days    : {args.embargo_days}")
    print(f"  purge loss/stock: {split_report['windows_lost_to_purge_per_company']} windows")
    print()
    ends = pd.Series([r["last_date"] for r in stocks.values()]).value_counts().sort_index()
    print("  last-bar dates (uneven by design, not a failure):")
    for day, count in ends.items():
        print(f"      {day}: {count}")
    breadth = pd.Series([r["breadth_median"] for r in stocks.values() if r["breadth_median"]])
    print(f"\n  breadth median across stocks: {breadth.median():.0f} "
          f"(min {breadth.min():.0f}, max {breadth.max():.0f})")
    thin = sum(r["thin_rows"] for r in stocks.values())
    print(f"  rows below breadth floor    : {thin:,}")
    print(f"\nwritten: {args.output}")


if __name__ == "__main__":
    main()
