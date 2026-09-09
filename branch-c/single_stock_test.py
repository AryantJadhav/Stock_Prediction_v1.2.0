"""Test Branch B on ONE randomly chosen stock, as a live-market run.

Everything here is measured against what the stock actually did next. The model
forecasts a return over 3 bars (the project's 3x rule); that return is applied
to the anchor close to give a forecast PRICE, and both are printed beside the
realised price so expected and real sit in the same table.

The baseline is deliberately the hardest honest one: "no change" -- predict that
the price in 3 bars equals the price now. Intraday returns are tiny, so this is
a strong baseline, and beating it is the only thing that would matter.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--bars-ahead", type=int, default=3)
    ap.add_argument("--bar-minutes", type=int, default=45)
    ap.add_argument("--stock", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    c = pd.read_parquet(args.corpus, columns=["company_id", "date", "close"])
    c["company_id"] = c["company_id"].astype(str)
    c["date"] = pd.to_datetime(c["date"])
    wide = c.pivot_table(index="date", columns="company_id", values="close")

    p = pd.read_parquet(args.predictions)
    p = p[p.status == "OK"] if "status" in p.columns else p
    p["company_id"] = p["company_id"].astype(str)
    p["date"] = pd.to_datetime(p["prediction_timestamp"])

    rng = np.random.default_rng(args.seed)
    eligible = sorted(set(p.company_id) & set(wide.columns))
    stock = args.stock or eligible[rng.integers(len(eligible))]

    n = args.bars_ahead
    d = p[p.company_id == stock].sort_values("date").set_index("date")
    d["actual_now"] = wide[stock].reindex(d.index)
    d["actual_future"] = wide[stock].shift(-n).reindex(d.index)
    d = d.dropna(subset=["actual_now", "actual_future", "close_q50"])
    if d.empty:
        raise SystemExit(f"{stock}: no realised outcomes to score against")

    d["expected_price"] = d["close_q50"]
    d["real_price"] = d["actual_future"]
    d["error"] = d["expected_price"] - d["real_price"]
    d["pred_return"] = d["relative_return_q50"]
    d["real_return"] = d["real_price"] / d["actual_now"] - 1.0
    d["in_band"] = (d["real_price"] >= d["close_q10"]) & (d["real_price"] <= d["close_q90"])

    mae = d["error"].abs().mean()
    # "No change": tomorrow's price is today's. The bar the model must clear.
    naive_mae = (d["actual_now"] - d["real_price"]).abs().mean()
    dir_hit = ((np.sign(d["pred_return"]) == np.sign(d["real_return"]))
               & (d["real_return"] != 0)).mean() * 100
    up_rate = (d["real_return"] > 0).mean() * 100
    always_up = max(up_rate, 100 - up_rate)

    bar = "=" * 78
    print(bar)
    print(f"  SINGLE-STOCK LIVE TEST  |  {stock}  |  {n} bars = "
          f"{n*args.bar_minutes} min ahead")
    print(f"  {d.index.min():%Y-%m-%d %H:%M} -> {d.index.max():%Y-%m-%d %H:%M}"
          f"   ({len(d)} predictions)")
    print(bar)
    print(f"  price range in window : Rs.{d['actual_now'].min():.2f} - "
          f"Rs.{d['actual_now'].max():.2f}")
    print()
    print("  ACCURACY")
    print(f"    model  mean abs error : Rs.{mae:.3f}")
    print(f"    'no change' baseline  : Rs.{naive_mae:.3f}")
    verdict = "BEATS" if mae < naive_mae else "LOSES TO"
    print(f"    -> model {verdict} the baseline "
          f"({(naive_mae-mae)/naive_mae*100:+.1f}% vs it)")
    print()
    print("  DIRECTION")
    print(f"    correct direction     : {dir_hit:.1f} %")
    print(f"    always-say-the-majority: {always_up:.1f} %  (the bar to beat)")
    print()
    print("  UNCERTAINTY BAND")
    print(f"    real price inside q10-q90 : {d['in_band'].mean()*100:.1f} %  (target 80%)")
    print()
    print("  FIRST 12 PREDICTIONS (expected vs real)")
    show = d[["actual_now", "expected_price", "real_price", "error",
              "pred_return", "real_return"]].head(12).round(4)
    show.columns = ["price_now", "expected", "real", "error", "pred_ret", "real_ret"]
    print(show.to_string())
    print(bar)

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        d[["actual_now", "close_q10", "expected_price", "close_q90", "real_price",
           "error", "pred_return", "real_return", "in_band"]].to_csv(args.out_csv)
        print(f"  full table -> {args.out_csv}")


if __name__ == "__main__":
    main()
