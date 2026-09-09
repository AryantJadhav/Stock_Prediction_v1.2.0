"""Actual vs predicted price for Branch B, one panel per horizon.

Branch B is read only. Nothing in branch-b/ is modified.

AN HONEST CAVEAT, STATED ON THE CHART ITSELF. Branch B does not predict price or
even absolute return -- it predicts RELATIVE return, the stock's move minus an
equal-weighted market proxy. To draw a price line at all, the market component
has to come from somewhere, and the only source is what the market actually did.

So the red line is:

    predicted_price = close * (1 + q50_relative + ACTUAL_market_return)

The market half is handed to the model for free. That makes the red line look
better than the model deserves in absolute terms -- but the GAP between red and
blue is still exactly `close * (q50 - actual_relative_return)`, i.e. purely the
model's own error, because the market term cancels. Read the gap, not the level.

Branch B also emits quantiles, unlike Branch C's point forecast, so the q10-q90
band is shaded. A well-calibrated band should contain the outcome about 80% of
the time, and the chart reports the measured coverage.

Only dates after the training cut-off are plotted, so nothing here is in-sample.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HORIZON_DAYS = {"h1": 1, "h2": 2, "h5": 5, "h10": 10}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",
                    default="../branch-b/production/predictions/2026-08-26/branch_b_predictions.parquet")
    ap.add_argument("--corpus", default="../branch-b/data/full_daily_corpus.parquet")
    ap.add_argument("--stock", default=None, help="default: most-covered stock")
    ap.add_argument("--start", default="2025-01-01", help="out-of-sample start")
    ap.add_argument("--out", type=Path, default=Path("production/branch_b_actual_vs_predicted.png"))
    args = ap.parse_args()

    px = pd.read_parquet(args.corpus, columns=["company_id", "date", "close"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px["company_id"] = px["company_id"].astype(str)

    # Equal-weighted market proxy: the same construction Branch B's target uses.
    wide = px.pivot_table(index="date", columns="company_id", values="close")
    fwd_market = {h: (wide.shift(-n) / wide - 1.0).mean(axis=1)
                  for h, n in HORIZON_DAYS.items()}

    pred = pd.read_parquet(args.predictions, columns=[
        "company_id", "prediction_timestamp", "horizon", "status",
        "relative_return_q10", "relative_return_q50", "relative_return_q90"])
    pred = pred[pred.status == "OK"]
    pred["date"] = pd.to_datetime(pred["prediction_timestamp"]).dt.normalize()
    pred["company_id"] = pred["company_id"].astype(str)
    pred = pred[pred["date"] >= pd.Timestamp(args.start)]

    stock = args.stock or pred.company_id.value_counts().idxmax()
    print(f"stock  : {stock}")

    fig, axes = plt.subplots(len(HORIZON_DAYS), 2, figsize=(16, 3.1 * len(HORIZON_DAYS)),
                             gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle(
        f"Branch B — actual vs predicted price   |   {stock}   |   out-of-sample from {args.start}\n"
        "red line = close x (1 + predicted RELATIVE return + ACTUAL market return); "
        "the market half is given, so read the GAP, not the level",
        fontsize=12, y=0.997)

    stock_px = px[px.company_id == stock].set_index("date")["close"].sort_index()

    for i, (h, n) in enumerate(HORIZON_DAYS.items()):
        ax, ax2 = axes[i, 0], axes[i, 1]
        sub = pred[(pred.company_id == stock) & (pred.horizon == h)].sort_values("date")
        if sub.empty:
            ax.text(0.5, 0.5, f"{h}: no predictions", ha="center", va="center")
            ax.axis("off"); ax2.axis("off")
            continue

        fwd_stock = (stock_px.shift(-n) / stock_px - 1.0)
        mkt = fwd_market[h]
        d = sub.set_index("date")
        d["close"] = stock_px.reindex(d.index)
        d["act_stock"] = fwd_stock.reindex(d.index)
        d["act_mkt"] = mkt.reindex(d.index)
        d = d.dropna(subset=["close", "act_stock", "act_mkt"])
        if d.empty:
            ax.text(0.5, 0.5, f"{h}: no realised outcomes", ha="center", va="center")
            ax.axis("off"); ax2.axis("off")
            continue

        act_price = d["close"] * (1.0 + d["act_stock"])
        pred_price = d["close"] * (1.0 + d["relative_return_q50"] + d["act_mkt"])
        lo = d["close"] * (1.0 + d["relative_return_q10"] + d["act_mkt"])
        hi = d["close"] * (1.0 + d["relative_return_q90"] + d["act_mkt"])
        x = np.arange(len(d))

        ax.fill_between(x, lo, hi, color="#d62728", alpha=0.15, label="q10-q90 band")
        ax.plot(x, act_price, color="#1f77b4", lw=1.4, label="actual price")
        ax.plot(x, pred_price, color="#d62728", lw=1.1, alpha=0.9, label="predicted (q50)")
        inside = float(((act_price >= lo) & (act_price <= hi)).mean() * 100)
        ax.set_title(f"{h}  —  {n} trading day{'s' if n > 1 else ''} ahead   "
                     f"({len(d)} predictions)   outcome inside q10-q90: {inside:.1f}% "
                     f"(target 80%)", fontsize=10, loc="left")
        ax.set_ylabel("price")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        if i == len(HORIZON_DAYS) - 1:
            ax.set_xlabel("prediction number (trading days)")

        # The market term cancels here: this is purely the model's own error.
        err = d["close"] * (d["relative_return_q50"] - (d["act_stock"] - d["act_mkt"]))
        ax2.plot(x, err, color="#7f2704", lw=0.9)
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
