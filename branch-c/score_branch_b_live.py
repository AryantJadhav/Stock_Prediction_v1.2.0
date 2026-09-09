"""Score Branch B's live predictions against realised outcomes.

WHAT BRANCH B ACTUALLY PREDICTS. Its target is `close` -- the raw price -- so
predict.py divides the forecast price by the anchor close to give a SIMPLE
forward return. Despite the column name `relative_return_q50` (kept for the
assembler's schema), nothing market-relative is involved. The realised value
compared here is therefore a plain forward return, with no market proxy
subtracted.

WHAT TO READ. The headline is the per-date cross-sectional IC: within each
moment, does the model rank stocks in the order they actually move? Pooled
correlation is reported alongside only to show the difference -- pooling mixes
ranking skill with market-level tracking and is the defect Branch C's evaluation
audit identified.

All t-statistics are overlap-adjusted. Predictions are made every bar while
horizons span several bars, so consecutive observations share return windows and
the naive t is inflated.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MIN_STOCKS = 20
import os
HORIZON_BARS = {f'h{h}': int(h) for h in
                os.environ.get('BRANCH_B_HORIZONS', '1,2,5,10').split(',')}
BAR_MINUTES = int(os.environ.get('BRANCH_B_BAR_MINUTES', '15'))


def summarise(series: pd.Series, overlap: int) -> dict:
    if len(series) < 3:
        return {"status": "not computed", "n": int(len(series))}
    mean, std, n = float(series.mean()), float(series.std(ddof=1)), len(series)
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else float("nan")
    return {
        "mean_ic": round(mean, 6),
        "median_ic": round(float(series.median()), 6),
        "t_raw": round(t, 3),
        "t_overlap_adjusted": round(t / math.sqrt(max(overlap, 1)), 3),
        "pct_positive": round(float((series > 0).mean() * 100), 1),
        "n_dates": int(n),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path,
                    default=Path("../branch-b/data/live_predictions_15m.parquet"))
    ap.add_argument("--corpus", type=Path,
                    default=Path("../branch-b/data/live_corpus_15m.parquet"))
    ap.add_argument("--out", type=Path, default=Path("production/branch_b_live_score.csv"))
    args = ap.parse_args()

    corpus = pd.read_parquet(args.corpus, columns=["company_id", "date", "close"])
    corpus["company_id"] = corpus["company_id"].astype(str)
    corpus["date"] = pd.to_datetime(corpus["date"])
    wide = corpus.pivot_table(index="date", columns="company_id", values="close")
    print(f"corpus: {len(corpus):,} rows, {wide.shape[1]} stocks, "
          f"{wide.shape[0]} timestamps", flush=True)

    pred = pd.read_parquet(args.predictions)
    pred = pred[pred.get("status", "OK") == "OK"] if "status" in pred.columns else pred
    pred["company_id"] = pred["company_id"].astype(str)
    pred["date"] = pd.to_datetime(pred["prediction_timestamp"])
    print(f"predictions: {len(pred):,} rows, horizons {sorted(pred.horizon.unique())}\n",
          flush=True)

    rows = []
    bar = "=" * 84
    print(bar)
    print("  Branch B 15m on LIVE data -- per-date cross-sectional IC is the honest measure")
    print(bar)

    for h, n_bars in HORIZON_BARS.items():
        sub = pred[pred.horizon == h]
        if sub.empty:
            continue
        # Realised SIMPLE return over n_bars. The model's target is the raw
        # close price, so its forecast return is price/anchor - 1 with no market
        # proxy subtracted. Comparing that to a market-EXCESS realised return
        # (which this script used to do) measures the wrong thing.
        fwd = wide.shift(-n_bars) / wide - 1.0
        actual = fwd.stack().rename("actual").reset_index()
        actual.columns = ["date", "company_id", "actual"]

        merged = sub.merge(actual, on=["company_id", "date"], how="inner").dropna(
            subset=["relative_return_q50", "actual"])
        if len(merged) < 100:
            print(f"\n  {h}: only {len(merged)} matched rows -- skipped")
            continue

        per_date = {}
        for ts, g in merged.groupby("date"):
            if len(g) < MIN_STOCKS:
                continue
            if g["relative_return_q50"].std() <= 1e-12 or g["actual"].std() <= 1e-12:
                continue
            ic, _ = stats.spearmanr(g["relative_return_q50"], g["actual"])
            if not np.isnan(ic):
                per_date[ts] = float(ic)
        series = pd.Series(per_date, dtype="float64")
        pooled, _ = stats.spearmanr(merged["relative_return_q50"], merged["actual"])
        res = summarise(series, overlap=n_bars)

        # Does the quantile band contain the outcome as often as it claims?
        inside = float(((merged["actual"] >= merged["relative_return_q10"]) &
                        (merged["actual"] <= merged["relative_return_q90"])).mean() * 100)

        print(f"\n  {h}  ({n_bars} bar{'s' if n_bars > 1 else ''} = {n_bars*BAR_MINUTES} min ahead)"
              f"   {len(merged):,} scored")
        if "mean_ic" in res:
            print(f"    per-date IC   {res['mean_ic']:+.6f}   "
                  f"t_adj {res['t_overlap_adjusted']:+.2f}   "
                  f"positive {res['pct_positive']:.1f}%   n={res['n_dates']}")
        print(f"    pooled IC     {pooled:+.6f}   (mixes ranking with market level)")
        print(f"    q10-q90 band  contains outcome {inside:.1f}%   (target 80%)")
        rows.append({"horizon": h, "bars_ahead": n_bars, "minutes_ahead": n_bars * 15,
                     "scored": len(merged), "pooled_ic": round(float(pooled), 6),
                     "band_coverage_pct": round(inside, 1), **res})

    print("\n" + bar)
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"  written -> {args.out}")


if __name__ == "__main__":
    main()
