"""Actual vs predicted price for ONE random stock, Branch B, on live data.

Branch B's target is `close` -- an actual price -- so no reconstruction is
needed. predict.py now emits `close_q10..q90` directly and the chart plots them
against the realised close. The earlier version of this file assumed the model
predicted a market-relative RETURN and rebuilt a price as
`close * (1 + q50 + actual_market_return)`, which handed the model the market's
move for free and fed a rupee value into a slot expecting ~0.004.

The q10-q90 band is drawn as measured, with its realised coverage printed in
each panel title against the 80% design target.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os
HORIZON_BARS = {f'h{h}': int(h) for h in
                os.environ.get('BRANCH_B_HORIZONS', '1,2,5,10').split(',')}
BAR_MINUTES = int(os.environ.get('BRANCH_B_BAR_MINUTES', '15'))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path,
                    default=Path("../branch-b/data/live_predictions_15m.parquet"))
    ap.add_argument("--corpus", type=Path,
                    default=Path("../branch-b/data/live_corpus_15m.parquet"))
    ap.add_argument("--stock", default=None, help="default: chosen at random")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path,
                    default=Path("production/branch_b_live_actual_vs_predicted.png"))
    args = ap.parse_args()

    corpus = pd.read_parquet(args.corpus, columns=["company_id", "date", "close"])
    corpus["company_id"] = corpus["company_id"].astype(str)
    corpus["date"] = pd.to_datetime(corpus["date"])
    wide = corpus.pivot_table(index="date", columns="company_id", values="close")

    pred = pd.read_parquet(args.predictions)
    if "status" in pred.columns:
        pred = pred[pred.status == "OK"]
    pred["company_id"] = pred["company_id"].astype(str)
    pred["date"] = pd.to_datetime(pred["prediction_timestamp"])

    rng = np.random.default_rng(args.seed)
    if args.stock:
        stock = args.stock
    else:
        eligible = sorted(set(pred.company_id) & set(wide.columns))
        stock = eligible[rng.integers(len(eligible))]
    print(f"stock (random): {stock}")

    px = wide[stock]
    fig, axes = plt.subplots(len(HORIZON_BARS), 2, figsize=(16, 3.1 * len(HORIZON_BARS)),
                             gridspec_kw={"width_ratios": [2.2, 1]}, squeeze=False)
    fig.suptitle(
        f"Branch B on LIVE data (stock_market_new_data)   |   {stock}   |   "
        f"{corpus.date.min():%Y-%m-%d} to {corpus.date.max():%Y-%m-%d}\n"
        "blue = realised close, red = model's forecast close (direct, nothing added)",
        fontsize=12, y=0.997)

    for i, (h, n) in enumerate(HORIZON_BARS.items()):
        ax, ax2 = axes[i, 0], axes[i, 1]
        sub = pred[(pred.company_id == stock) & (pred.horizon == h)].sort_values("date")

        d = sub.set_index("date")
        d["close"] = px.reindex(d.index)
        # The realised PRICE n bars after the anchor -- the thing the model
        # forecasts, compared directly with no market term in between.
        d["act_future"] = px.shift(-n).reindex(d.index)
        d = d.dropna(subset=["close", "act_future", "close_q50"])
        if d.empty:
            ax.text(0.5, 0.5, f"{h}: no realised outcomes", ha="center", va="center")
            ax.axis("off"); ax2.axis("off")
            continue

        act_price = d["act_future"]
        pred_price = d["close_q50"]
        lo, hi = d["close_q10"], d["close_q90"]
        x = np.arange(len(d))

        ax.fill_between(x, lo, hi, color="#d62728", alpha=0.15, label="q10-q90 band")
        ax.plot(x, act_price, color="#1f77b4", lw=1.3, label="actual price")
        ax.plot(x, pred_price, color="#d62728", lw=1.0, alpha=0.9, label="predicted (q50)")
        inside = float(((act_price >= lo) & (act_price <= hi)).mean() * 100)
        ax.set_title(f"{h}  —  {n} bar{'s' if n > 1 else ''} = {n*BAR_MINUTES} min ahead   "
                     f"({len(d)} predictions)   outcome inside band: {inside:.1f}% "
                     f"(target 80%)", fontsize=10, loc="left")
        ax.set_ylabel("price")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        day = pd.Series(d.index).dt.normalize()
        for b in np.flatnonzero(day.ne(day.shift()).to_numpy())[1:]:
            ax.axvline(b, color="grey", lw=0.4, alpha=0.3)
        if i == len(HORIZON_BARS) - 1:
            ax.set_xlabel("prediction number (15-minute bars; sessions separated by grey lines)")

        err = pred_price - act_price
        ax2.plot(x, err, color="#7f2704", lw=0.8)
        ax2.axhline(0, color="black", lw=0.8)
        ax2.set_title(f"error from the model alone   mean abs = {err.abs().mean():.2f}",
                      fontsize=9, loc="left")
        ax2.set_ylabel("price error")
        ax2.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.975))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
