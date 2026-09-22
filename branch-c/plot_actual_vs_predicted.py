"""Line charts of actual vs predicted PRICE, one panel per horizon.

The backtest records returns; a price is what a reader actually recognises, so
both are reconstructed from the anchor price:

    predicted_price = anchor_price * (1 + predicted_return)
    actual_price    = anchor_price * (1 + actual_return)

Both start from the SAME anchor price, so the vertical gap between the lines is
exactly the model's error and nothing else.

ONE THING TO WATCH WHEN READING THESE. Predicted and actual will look almost
identical at short horizons. That is not accuracy -- it is because a 9-minute
move is tiny next to the share price, so both lines mostly trace the anchor
price itself. The residual panel underneath plots (predicted - actual) directly,
which is where the real behaviour is visible. A price chart alone would flatter
the model badly.

Sessions are plotted on a positional x-axis rather than a time axis, so the
overnight gaps do not stretch the chart into unreadable flat stretches.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="production/live_backtest_20.partial.csv")
    ap.add_argument("--stock", default=None, help="default: the one with most rows")
    ap.add_argument("--out", type=Path, default=Path("production/actual_vs_predicted.png"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["anchor_time"])
    stock = args.stock or df.company_id.value_counts().idxmax()
    d = df[df.company_id == stock].sort_values("anchor_time").reset_index(drop=True)

    horizons = [c[:-len("_pred_return")] for c in d.columns if c.endswith("_pred_return")]
    ahead = {"3m": "9 min", "5m": "15 min", "15m": "45 min",
             "45m": "135 min", "1h": "180 min", "1d": "3 days"}

    fig, axes = plt.subplots(len(horizons), 2, figsize=(16, 3.0 * len(horizons)),
                             gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle(f"Branch C — actual vs predicted price   |   {stock}   |   "
                 f"{d.anchor_time.min():%Y-%m-%d} to {d.anchor_time.max():%Y-%m-%d}",
                 fontsize=14, y=0.995)

    for i, h in enumerate(horizons):
        sub = d[d[f"{h}_actual_return"].notna()].reset_index(drop=True)
        ax, ax2 = axes[i, 0], axes[i, 1]
        if sub.empty:
            ax.text(0.5, 0.5, f"{h}: no realised outcomes", ha="center", va="center")
            ax.axis("off"); ax2.axis("off")
            continue

        anchor = sub["price_at_anchor"].to_numpy()
        pred_price = anchor * (1.0 + sub[f"{h}_pred_return"].to_numpy())
        act_price = anchor * (1.0 + sub[f"{h}_actual_return"].to_numpy())
        x = np.arange(len(sub))

        ax.plot(x, act_price, color="#1f77b4", lw=1.3, label="actual price")
        ax.plot(x, pred_price, color="#d62728", lw=1.1, alpha=0.85, label="predicted price")
        ax.set_ylabel("price")
        ax.set_title(f"{h}  —  predicting {ahead.get(h, h)} ahead   "
                     f"({len(sub)} predictions)", fontsize=10, loc="left")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        # Session boundaries, so the reader can see where days change.
        day = sub.anchor_time.dt.normalize()
        for b in np.flatnonzero(day.ne(day.shift()).to_numpy())[1:]:
            ax.axvline(b, color="grey", lw=0.5, alpha=0.35)
        if i == len(horizons) - 1:
            ax.set_xlabel("prediction number (sessions separated by grey lines)")

        err = pred_price - act_price
        ax2.plot(x, err, color="#7f2704", lw=0.9)
        ax2.axhline(0, color="black", lw=0.8)
        mae = float(np.abs(err).mean())
        ax2.set_title(f"error (predicted − actual)   mean abs = {mae:.2f}",
                      fontsize=9, loc="left")
        ax2.grid(alpha=0.25)
        ax2.set_ylabel("price error")

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"stock   : {stock}")
    print(f"rows    : {len(d)}")
    print(f"written : {args.out}")


if __name__ == "__main__":
    main()
