"""Charts for test_new_data.py: all stocks, then the randomly drawn stock.

    python plot_new_data_test.py     ->  artifacts/new_data_test/new_data_test_<stock>.png
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from branch_d.config import BRANCH_ROOT

OUT = BRANCH_ROOT / "artifacts" / "new_data_test"
GATE = BRANCH_ROOT / "artifacts" / "v2" / "branch_d_v2_relational"
TFS = ["3m", "5m", "15m", "45m", "1h"]
MODEL, REV, GREY = "#2a78d6", "#eb6834", "#8a8983"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def main() -> None:
    s = json.loads((OUT / "summary.json").read_text())
    rs = s["random_stock"]
    stock, sym = rs["company_id"], rs.get("symbol") or rs["company_id"].upper()
    tfs = [t for t in TFS if t in s["timeframes"]]
    old = {t: json.loads((GATE / t / "summary.json").read_text())["pooled_xs_auc"]["full"] for t in tfs}

    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))
    sessions = s["data"]["sessions"]
    fig.suptitle(f"Branch D on new, never-seen data  ·  {sessions[0]} → {sessions[-1]}  ·  "
                 f"{len(sessions)} trading days, {s['data']['stocks']} stocks  ·  random stock: {sym}",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)

    # A. All stocks: ranking skill per timeframe
    a = ax[0, 0]
    x = np.arange(len(tfs)); w = 0.36
    m = [s["timeframes"][t]["xs_auc_full"] for t in tfs]
    r = [s["timeframes"][t]["xs_auc_reversal"] for t in tfs]
    a.bar(x - w / 2 - 0.01, m, w, color=MODEL, label="Branch D model (new data)")
    a.bar(x + w / 2 + 0.01, r, w, color=REV, label="Bounce-back rule (new data)")
    a.scatter(x - w / 2 - 0.01, [old[t] for t in tfs], marker="_", s=380, color=INK, linewidths=2,
              label="Branch D in old test (2023–26)", zorder=3)
    for i, v in enumerate(m):
        a.text(i - w / 2 - 0.01, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    a.axhline(0.5, color=GREY, lw=1.2, ls="--")
    a.set_ylim(0.49, 0.595); a.set_xticks(x, tfs); a.grid(axis="x", visible=False)
    a.set_title("All 510 stocks: how well it ranks who beats the market next bar")
    a.set_ylabel("ranking score (AUC)  ·  dashed 0.5 = pure guessing"); a.legend(loc="upper right", fontsize=8.5)

    # B. Random stock: price across the test days
    sc = pd.read_parquet(OUT / "scores_3m.parquet")
    g = sc[sc.company_id == stock].sort_values("timestamp").reset_index(drop=True)
    b = ax[0, 1]
    b.plot(g.index, g["close"], color=INK2, lw=1.2)
    gaps = [i for i in range(1, len(g)) if (g["day"].iloc[i] - g["day"].iloc[i - 1]).days > 4]
    for i in gaps:
        b.axvline(i, color=GREY, lw=0.8, ls=":")
        b.text(i + 8, b.get_ylim()[1], "data gap", fontsize=8, color=INK2, va="top")
    days = g.groupby("day").head(1)
    step = max(1, len(days) // 6)
    b.set_xticks(days.index[::step], [d.strftime("%d %b") for d in days["day"].iloc[::step]])
    b.set_title(f"{sym}: price over the test days ({rs['by_timeframe']['3m']['price_change_pct']:+.1f}%)")
    b.set_ylabel("price (₹)"); b.grid(axis="x", visible=False)

    # C. Random stock: cumulative gross result of following each signal (3m bars)
    c = ax[1, 0]
    side = np.where(g["percentile"] > 0.5, 1, -1)
    rside = np.where(g["reversal"] > 0, 1, -1)
    c.plot(g.index, np.cumsum(side * g["next_abnormal"]) * 100, color=MODEL, lw=2, label="following Branch D")
    c.plot(g.index, np.cumsum(rside * g["next_abnormal"]) * 100, color=REV, lw=2, label="following bounce-back rule")
    c.plot(g.index, np.cumsum(g["next_abnormal"]) * 100, color=GREY, lw=1.5, ls="--", label="just holding (vs market)")
    c.axhline(0, color=GREY, lw=0.8)
    for lbl, y, col in (("Branch D", np.sum(side * g["next_abnormal"]) * 100, MODEL),
                        ("bounce-back", np.sum(rside * g["next_abnormal"]) * 100, REV)):
        c.annotate(f"{y:+.1f}%", (len(g) - 1, y), xytext=(4, 0), textcoords="offset points",
                   fontsize=9, color=INK, va="center")
    c.set_xticks(days.index[::step], [d.strftime("%d %b") for d in days["day"].iloc[::step]])
    c.set_xlim(0, len(g) * 1.07)
    c.set_title(f"{sym} on 3-minute bars: running total, before trading costs")
    c.set_ylabel("cumulative return vs market (%)"); c.legend(loc="upper left", fontsize=8.5)
    c.grid(axis="x", visible=False)

    # D. Random stock: how often each call was right, per timeframe
    d = ax[1, 1]
    bt = rs["by_timeframe"]
    hm = [bt[t]["hit_rate_model_pct"] for t in tfs]
    hr = [bt[t]["hit_rate_reversal_pct"] for t in tfs]
    d.bar(x - w / 2 - 0.01, hm, w, color=MODEL, label="Branch D")
    d.bar(x + w / 2 + 0.01, hr, w, color=REV, label="bounce-back rule")
    for i, v in enumerate(hm):
        d.text(i - w / 2 - 0.01, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    d.axhline(50, color=GREY, lw=1.2, ls="--")
    d.set_ylim(35, 62); d.set_xticks(x, [t + chr(10) + str(bt[t]['bars']) + ' bars' for t in tfs]); d.grid(axis="x", visible=False)
    d.set_title(f"{sym}: % of bars where 'beats the market next bar' was called right")
    d.set_ylabel("correct calls (%)  ·  dashed 50% = coin toss"); d.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / f"new_data_test_{stock}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
