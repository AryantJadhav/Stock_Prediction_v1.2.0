"""Post-hoc diagnosis of why the v2 gate failed. Read-only: uses the saved run
outputs and reads the data; changes nothing. Exploratory -- it cannot change the
verdict, only explain it.

    python diagnose_failure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.config import load_config  # noqa: E402
from branch_d.data.loader import load_data  # noqa: E402

EXP = "branch_d_trnet_macro_v2"
ART = ROOT / "artifacts" / EXP


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(np.unique(y[ok])) == 2 else None


def xs_auc(df, score, min_stocks=20):
    vals = [auc(g.y_up, g[score]) for _, g in df.groupby("date") if len(g) >= min_stocks]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals))


def main():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    results = json.loads((ART / "results.json").read_text())
    preds = pd.read_parquet(ART / "test_predictions.parquet")
    data = load_data(cfg.data)

    stocks = data.frame[~data.frame.company_id.isin(data.macro_ids)]
    close = stocks.pivot(index="date", columns="company_id", values="close").reindex(data.calendar)
    lc = np.log(close)
    feats = pd.DataFrame({
        "r_last": (lc - lc.shift(1)).stack(),
        "mom15": (lc - lc.shift(15)).stack(),
        "r_next": (lc.shift(-1) - lc).stack(),
    }).rename_axis(["date", "company_id"]).reset_index()

    wide = preds.pivot_table(index=["date", "company_id", "y_up"], columns="variant",
                             values="p_up").reset_index()
    df = wide.merge(feats, on=["date", "company_id"], how="left")
    mkt = df.groupby("date").r_next.mean().rename("mkt_next")
    df = df.join(mkt, on="date")
    out = {}

    # 1-2. How much of a stock's direction is just the market's direction?
    same = (np.sign(df.r_next) == np.sign(df.mkt_next)).mean()
    out["market"] = {
        "share_of_stock_days_moving_with_market": round(float(same), 3),
        "auc_if_you_knew_tomorrows_market_perfectly": round(auc(df.y_up, df.mkt_next), 3),
        "model_market_timing_auc_full": round(auc(
            (df.groupby("date").mkt_next.first() > 0).astype(int),
            df.groupby("date").full.mean()), 4),
        "model_market_timing_auc_no_graph": round(auc(
            (df.groupby("date").mkt_next.first() > 0).astype(int),
            df.groupby("date").no_graph.mean()), 4),
        "days": int(df.date.nunique()),
    }

    # 3. Do the graph models tell stocks apart at all?
    disp = df.groupby("date")[["full", "stock_graph", "no_graph"]].std().median()
    out["prediction_spread_across_stocks_per_day_pp"] = (disp * 100).round(3).to_dict()
    a = sp.load_npz(ROOT / "models" / EXP / "fold6" / "full_a_hat.npz").tocsr()
    a2 = (a @ a).toarray()
    nodes = json.loads((ROOT / "models" / EXP / "fold6" / "full_nodes.json").read_text())
    is_stock = ~np.array([n.startswith("macro:") for n in nodes])
    self_share = (np.diag(a2) / a2.sum(axis=1))[is_stock]
    out["graph_fold6"] = {
        "own_signal_share_after_2_layers_median": round(float(np.median(self_share)), 3),
        "own_signal_share_after_2_layers_p90": round(float(np.quantile(self_share, 0.9)), 3),
        "nodes_reached_in_2_hops_median": int(np.median((a2[is_stock] > 1e-9).sum(axis=1))),
    }

    # 4. Did the model learn anything, even on training data?
    seeds = [s for f in results["folds"] for v in f["variants"].values() for s in v["seeds"]]
    first = [s["history"][0]["train_loss"] for s in seeds]
    low = [min(h["train_loss"] for h in s["history"]) for s in seeds]
    out["training"] = {
        "coin_flip_loss_ln2": round(float(np.log(2)), 4),
        "train_loss_epoch1_median": round(float(np.median(first)), 4),
        "train_loss_best_median": round(float(np.median(low)), 4),
        "best_val_auc_median": round(float(np.median([s["best_val_auc"] for s in seeds])), 4),
        "share_of_runs_best_at_epoch_1_to_3": round(float(np.mean([s["best_epoch"] <= 3 for s in seeds])), 3),
    }

    # 5. Simple rules on exactly the same test stock-days
    df["reversal"] = -df.r_last
    df["momentum"] = df.mom15
    rules = {}
    for name in ("full", "stock_graph", "no_graph", "reversal", "momentum"):
        rules[name] = {"auc": round(auc(df.y_up, df[name]), 4), "cross_sectional_auc": round(xs_auc(df, name), 4)}
    out["same_samples"] = rules
    corr = df.groupby("date").apply(lambda g: g.no_graph.corr(g.reversal, method="spearman")).mean()
    out["no_graph_rank_corr_with_reversal"] = round(float(corr), 3)
    corr_f = df.groupby("date").apply(lambda g: g.full.corr(g.reversal, method="spearman")).mean()
    out["full_rank_corr_with_reversal"] = round(float(corr_f), 3)

    # 6. Is the label mostly noise? Look only at big moves.
    big = df[df.r_next.abs() > 0.02]
    small = df[df.r_next.abs() < 0.005]
    out["move_size"] = {
        "share_of_days_under_0.5pct": round(len(small) / len(df), 3),
        "auc_full_big_moves_over_2pct": round(auc(big.y_up, big.full), 4),
        "auc_no_graph_big_moves_over_2pct": round(auc(big.y_up, big.no_graph), 4),
        "auc_reversal_big_moves_over_2pct": round(auc(big.y_up, big.reversal), 4),
    }

    (ART / "diagnosis.json").write_text(json.dumps(out, indent=2), newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
