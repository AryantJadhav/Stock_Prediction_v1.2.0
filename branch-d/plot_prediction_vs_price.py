"""One stock, one day: Branch D's call at every bar drawn on the real price.

    python plot_prediction_vs_price.py [--stock irctc] [--day 2026-09-22] [--tf 3m]
Reads artifacts/new_data_test/scores_<tf>.parquet (from test_new_data.py).
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from branch_d.config import BRANCH_ROOT

OUT = BRANCH_ROOT / "artifacts" / "new_data_test"
UP, DOWN, INK, INK2, GRID, GREY = "#1baf7a", "#e34948", "#0b0b0b", "#52514e", "#e6e5e0", "#8a8983"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock", default="irctc")
    ap.add_argument("--day", default="2026-09-22")
    ap.add_argument("--tf", default="3m")
    a = ap.parse_args()
    sc = pd.read_parquet(OUT / f"scores_{a.tf}.parquet")
    g = sc[(sc.company_id == a.stock) & (sc.day == pd.Timestamp(a.day))].sort_values("timestamp").reset_index(drop=True)
    if g.empty:
        raise SystemExit(f"no bars for {a.stock} on {a.day}")
    call_up = g["percentile"] > 0.5          # model: beats the market next bar
    right = call_up.astype(int) == g["y"]
    t = g["timestamp"]

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    fig, (p1, p2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True, height_ratios=[3, 2])
    fig.suptitle(f"{a.stock.upper()} on {pd.Timestamp(a.day):%d %b %Y}, {a.tf} bars:  "
                 f"Branch D called {right.mean() * 100:.0f}% of {len(g)} bars right",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)

    # 1. Real market price, with the model's call at each bar
    p1.plot(t, g["close"], color=INK2, lw=1.4, label="market price (real)", zorder=2)
    p1.scatter(t[call_up], g["close"][call_up], marker="^", s=38, color=UP, zorder=3,
               label="model: will BEAT the market next bar")
    p1.scatter(t[~call_up], g["close"][~call_up], marker="v", s=38, color=DOWN, zorder=3,
               label="model: will LAG the market next bar")
    p1.set_title("Grey line = real price.  Arrows = Branch D's prediction made at that bar")
    p1.set_ylabel("price (₹)"); p1.legend(loc="best", fontsize=9)

    # 2. Prediction strength vs what actually happened
    x = np.arange(len(g))
    p2.axhline(0.5, color=GREY, lw=1, ls="--")
    p2.plot(t, g["percentile"], color=INK2, lw=1, alpha=0.6, zorder=1)
    p2.scatter(t[right], g["percentile"][right], s=22, color=UP, zorder=2, label="call was right")
    p2.scatter(t[~right], g["percentile"][~right], s=22, color=DOWN, marker="x", zorder=2, label="call was wrong")
    p2.set_ylim(0, 1)
    p2.set_title("How strongly the model believed 'will beat the market'  (above 0.5 = yes, below = no)")
    p2.set_ylabel("model's rank among all stocks\n(1 = most likely to beat)"); p2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9, ncol=2)
    p2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / f"prediction_vs_price_{a.stock}_{a.day}_{a.tf}.png"
    fig.savefig(out, dpi=130)
    print(out, f"right {right.sum()}/{len(g)}")


if __name__ == "__main__":
    main()
