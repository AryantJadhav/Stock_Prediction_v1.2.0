"""S4 -- does Branch C rank stocks differently from Branch B, and does it add?

This is the one measurement the frozen gate named but did not compute. It CANNOT
overturn the FAIL verdict: the gate states plainly that the additivity argument
"may not be asserted from a failing primary result". What it answers is a
forward-looking question -- whether the multi-timeframe approach sees anything
Branch B does not -- which is the evidence that would justify, or rule out, ever
attempting a Branch C variant again.

Three things are measured, per date, on the overlapping universe:

  1. rank correlation between the two models' predictions (are they different?)
  2. each model's own IC on the shared rows (a like-for-like baseline)
  3. the IC of an equal-weight blend of their ranks (does combining beat B alone?)

Point 3 is the one that matters. Low correlation alone is not value -- noise is
uncorrelated with everything. A signal is additive only if adding it makes the
combination better.

Branch B artifacts are read, never modified.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HORIZON = 5
# Branch B stores the horizon as a LABEL ("h5"), not an integer. Filtering on
# the int silently matched nothing and looked like "no overlap".
HORIZON_LABEL = f"h{HORIZON}"
MIN_STOCKS = 20


def per_date_ic(frame: pd.DataFrame, pred_col: str) -> pd.Series:
    """Spearman IC per date; dates with too few names or no spread are dropped."""
    out = {}
    for day, group in frame.groupby("date"):
        if len(group) < MIN_STOCKS:
            continue
        if group[pred_col].std() <= 1e-12 or group["actual"].std() <= 1e-12:
            continue
        ic, _ = stats.spearmanr(group[pred_col], group["actual"])
        if not np.isnan(ic):
            out[day] = float(ic)
    return pd.Series(out, dtype="float64")


def summarise(series: pd.Series, label: str) -> dict:
    if len(series) < 3:
        return {"label": label, "status": "not computed", "n_dates": int(len(series))}
    mean, std, n = float(series.mean()), float(series.std(ddof=1)), len(series)
    t_raw = mean / (std / math.sqrt(n)) if std > 1e-12 else None
    return {
        "label": label,
        "mean_ic": mean,
        "median_ic": float(series.median()),
        "ic_std": std,
        "t_raw": t_raw,
        # Daily predictions over a 5-day horizon share 4/5 of their window.
        "t_overlap_adjusted": (t_raw / math.sqrt(HORIZON)) if t_raw is not None else None,
        "pct_positive_dates": float((series > 0).mean() * 100.0),
        "n_dates": int(n),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--branch-c", type=Path,
                    default=Path("artifacts/gate_run/gate_evaluation/test_predictions.parquet"))
    ap.add_argument("--branch-b", type=Path,
                    default=Path("../branch-b/production/predictions/2026-08-26/branch_b_predictions.parquet"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/gate_run/additivity"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    c = pd.read_parquet(args.branch_c)
    c["date"] = pd.to_datetime(c["timestamp"]).dt.normalize()
    c["company_id"] = c["company_id"].astype(str)
    print(f"Branch C: {len(c):,} rows, {c.company_id.nunique()} companies, "
          f"{c.date.nunique()} dates", flush=True)

    b = pd.read_parquet(args.branch_b, columns=[
        "company_id", "prediction_timestamp", "horizon",
        "relative_return_q50", "cross_sectional_percentile", "status"])
    b = b[b["horizon"].astype(str) == HORIZON_LABEL]
    if "status" in b.columns:
        b = b[b["status"] == "OK"]
    b["date"] = pd.to_datetime(b["prediction_timestamp"]).dt.normalize()
    b["company_id"] = b["company_id"].astype(str)
    print(f"Branch B: {len(b):,} rows at h{HORIZON}, {b.company_id.nunique()} companies, "
          f"{b.date.nunique()} dates", flush=True)

    merged = c.merge(b[["company_id", "date", "relative_return_q50",
                        "cross_sectional_percentile"]],
                     on=["company_id", "date"], how="inner")
    print(f"\noverlap : {len(merged):,} rows, {merged.date.nunique()} dates, "
          f"{merged.company_id.nunique()} companies", flush=True)

    if merged.empty or merged.date.nunique() < 3:
        report = {"status": "not computed",
                  "reason": "Branch B predictions do not overlap Branch C's test window",
                  "branch_c_window": [str(c.date.min()), str(c.date.max())],
                  "branch_b_window": [str(b.date.min()), str(b.date.max())],
                  "overlap_rows": int(len(merged))}
        (args.out / "additivity.json").write_text(json.dumps(report, indent=2))
        print("\nNOT COMPUTED -- no usable overlap. Written anyway so the gap is explicit.")
        return

    # Ranks within each date, so the two models are compared on a common scale.
    merged["c_rank"] = merged.groupby("date")["pred"].rank(pct=True)
    merged["b_rank"] = merged.groupby("date")["relative_return_q50"].rank(pct=True)
    merged["blend_rank"] = (merged["c_rank"] + merged["b_rank"]) / 2.0

    agreement = merged.groupby("date").apply(
        lambda g: stats.spearmanr(g["c_rank"], g["b_rank"])[0]
        if len(g) >= MIN_STOCKS and g["c_rank"].std() > 0 and g["b_rank"].std() > 0
        else np.nan, include_groups=False).dropna()

    ic_c = per_date_ic(merged, "c_rank")
    ic_b = per_date_ic(merged, "b_rank")
    ic_blend = per_date_ic(merged, "blend_rank")

    report = {
        "overlap_rows": int(len(merged)),
        "overlap_dates": int(merged.date.nunique()),
        "overlap_companies": int(merged.company_id.nunique()),
        "window": [str(merged.date.min().date()), str(merged.date.max().date())],
        "rank_agreement": {
            "mean": float(agreement.mean()),
            "median": float(agreement.median()),
            "std": float(agreement.std(ddof=1)),
            "n_dates": int(len(agreement)),
        },
        "branch_c_alone": summarise(ic_c, "Branch C"),
        "branch_b_alone": summarise(ic_b, "Branch B"),
        "equal_weight_blend": summarise(ic_blend, "50/50 blend"),
    }
    blend_mean = report["equal_weight_blend"].get("mean_ic")
    b_mean = report["branch_b_alone"].get("mean_ic")
    if blend_mean is not None and b_mean is not None:
        report["blend_minus_branch_b"] = blend_mean - b_mean
        report["verdict"] = ("additive" if blend_mean > b_mean else "not additive")

    (args.out / "additivity.json").write_text(json.dumps(report, indent=2, default=str))
    pd.DataFrame({"agreement": agreement, "ic_c": ic_c, "ic_b": ic_b,
                  "ic_blend": ic_blend}).to_csv(args.out / "per_date.csv")

    bar = "=" * 66
    print("\n" + bar)
    print(f"  rank agreement C vs B : mean {agreement.mean():+.4f}  "
          f"median {agreement.median():+.4f}   ({len(agreement)} dates)")
    print(bar)
    for key in ("branch_c_alone", "branch_b_alone", "equal_weight_blend"):
        r = report[key]
        if "mean_ic" not in r:
            print(f"  {r['label']:<12s} not computed")
            continue
        print(f"  {r['label']:<12s} IC {r['mean_ic']:+.6f}   "
              f"t_adj {r['t_overlap_adjusted']:+.3f}   "
              f"pos {r['pct_positive_dates']:.1f}%   n={r['n_dates']}")
    print(bar)
    if "verdict" in report:
        print(f"  blend - Branch B alone : {report['blend_minus_branch_b']:+.6f}")
        print(f"  VERDICT: {report['verdict'].upper()}")
    print(bar)
    print(f"\n  written -> {args.out}")


if __name__ == "__main__":
    main()
