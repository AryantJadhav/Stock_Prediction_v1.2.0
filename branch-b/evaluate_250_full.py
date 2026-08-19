#!/usr/bin/env python3
"""Comprehensive 250-stock evaluation — Sections A through G.

Run inside Docker:
    python /app/evaluate_250_full.py

Does NOT modify any code, checkpoints, or training state.
"""

import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from pytorch_forecasting import TemporalFusionTransformer

from branch_b.config import DailyConfig, ModelConfig
from branch_b.daily import (
    build_daily_dataset, daily_categorical_manifest,
    filter_sufficient_history, make_daily_encoders, prepare_daily_frame,
)
from branch_b.train_daily import purged_splits
from branch_b.evaluate import horizon_metrics, quantile_crossing_metrics

try:
    from sklearn.metrics import roc_auc_score, brier_score_loss
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    warnings.warn("sklearn unavailable — AUC / Brier will be skipped")


def to_np(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def ic_per_date(pred_ret, actual_ret, dates, min_stocks=10):
    df = pd.DataFrame({"p": pred_ret.values if hasattr(pred_ret, "values") else pred_ret,
                        "a": actual_ret.values if hasattr(actual_ret, "values") else actual_ret,
                        "d": dates.values if hasattr(dates, "values") else dates})
    rows = []
    for dt, g in df.groupby("d"):
        if len(g) < min_stocks:
            continue
        ic, pv = spearmanr(g["p"], g["a"])
        if np.isnan(ic):
            continue
        rows.append({"date": dt, "ic": ic, "pval": pv, "n": len(g)})
    return pd.DataFrame(rows)


def ic_stats(ic_df):
    if ic_df.empty:
        return dict(ic_mean=None, ic_std=None, ic_ir=None, t_stat=None,
                    pct_positive=None, n_dates=0)
    ic = ic_df["ic"]
    m, s = float(ic.mean()), float(ic.std())
    ir = m / (s + 1e-12)
    return dict(ic_mean=m, ic_std=s, ic_ir=ir,
                t_stat=ir * np.sqrt(len(ic)),
                pct_positive=float((ic > 0).mean() * 100),
                n_dates=len(ic))


def decile_stats(pred_ret, actual_ret, dates, nq=10, min_stocks=20):
    df = pd.DataFrame({"p": np.asarray(pred_ret), "a": np.asarray(actual_ret),
                        "d": np.asarray(dates)})
    buckets = defaultdict(list)
    ls = []
    for dt, g in df.groupby("d"):
        if len(g) < min_stocks:
            continue
        g = g.copy()
        try:
            g["q"] = pd.qcut(g["p"].rank(method="first"), nq, labels=range(1, nq + 1))
        except ValueError:
            continue
        for qv, qg in g.groupby("q", observed=True):
            buckets[int(qv)].append(float(qg["a"].mean()))
        top = g.loc[g["q"] == nq, "a"].mean()
        bot = g.loc[g["q"] == 1, "a"].mean()
        ls.append(top - bot)
    nd = len(ls)
    return dict(
        decile_pct={f"d{i}": float(np.mean(buckets[i]) * 100) if buckets[i] else None
                    for i in range(1, nq + 1)},
        ls_spread_pct=float(np.mean(ls) * 100) if ls else None,
        ls_std_pct=float(np.std(ls) * 100) if ls else None,
        ls_pos_pct=float(sum(s > 0 for s in ls) / nd * 100) if nd else None,
        n_dates=nd,
    )


def sector_neutral_ic(pred_ret, actual_ret, dates, sectors, min_stocks=5):
    df = pd.DataFrame({"p": np.asarray(pred_ret), "a": np.asarray(actual_ret),
                        "d": np.asarray(dates), "s": np.asarray(sectors)})
    for col in ("p", "a"):
        df[col] = df.groupby(["d", "s"])[col].transform(
            lambda x: x - x.mean() if len(x) >= 2 else x * 0)
    return ic_per_date(df["p"], df["a"], df["d"], min_stocks=min_stocks)


def prob_up_from_quantiles(q_pred, naive_val, q_levels):
    """P(actual > naive) via CDF interpolation over sorted quantile preds."""
    sq = np.sort(q_pred)
    ql = np.array(q_levels)
    if naive_val <= sq[0]:
        return 1.0 - ql[0]
    if naive_val >= sq[-1]:
        return 1.0 - ql[-1]
    for i in range(len(ql) - 1):
        if sq[i] <= naive_val <= sq[i + 1]:
            d = sq[i + 1] - sq[i]
            f = (naive_val - sq[i]) / (d + 1e-12) if d > 1e-12 else 0.5
            alpha = ql[i] + f * (ql[i + 1] - ql[i])
            return 1.0 - alpha
    return 0.5


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    CORPUS = Path("/app/data/corpus_250.parquet")
    CKPT   = Path("/app/artifacts_250/model_250.ckpt")
    OUTPUT = Path("/app/artifacts_250/eval_250_full.json")
    EMBARGO = 5
    BATCH   = 64
    HEADLINE = [1, 2, 5, 10]

    print("=" * 90)
    print("  BRANCH B — 250-STOCK COMPREHENSIVE EVALUATION")
    print("=" * 90, flush=True)

    # ── data ──────────────────────────────────────────────────────────────
    config = DailyConfig(parquet_path=CORPUS)
    frame = pd.read_parquet(CORPUS)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)
    train_f, val_f, test_f, split = purged_splits(prepared, config, EMBARGO)

    print(f"[data] rows: {len(prepared):,}  companies: {prepared['company_id'].nunique()}")
    print(f"[split] train={len(train_f):,}  val={len(val_f):,}  test={len(test_f):,}")
    print(f"[split] test: {split['date_ranges']['test']}")

    encoders = make_daily_encoders(daily_categorical_manifest(prepared))
    test_ds  = build_daily_dataset(test_f, config, encoders)
    val_ds   = build_daily_dataset(val_f, config, encoders)
    test_ldr = test_ds.to_dataloader(train=False, batch_size=BATCH, num_workers=0)
    val_ldr  = val_ds.to_dataloader(train=False, batch_size=BATCH, num_workers=0)
    print(f"[windows] test={len(test_ds):,}  val={len(val_ds):,}", flush=True)

    # ── model ─────────────────────────────────────────────────────────────
    model = TemporalFusionTransformer.load_from_checkpoint(str(CKPT)).eval()
    quantiles = list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles)
    mid = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    print(f"[model] quantiles={quantiles}  median@idx={mid}", flush=True)

    # ── predict test ──────────────────────────────────────────────────────
    print("[predict] test set ...", flush=True)
    with torch.no_grad():
        res = model.predict(test_ldr, mode="quantiles", return_x=True)
    pred   = to_np(res.output if hasattr(res, "output") else res[0]).astype("f8")
    x      = res.x if hasattr(res, "x") else res[1]
    actual = to_np(x["decoder_target"]).astype("f8")
    enc    = to_np(x["encoder_target"]).astype("f8")
    naive  = np.repeat(enc[:, -1:], actual.shape[1], axis=1)
    N, H, Q = pred.shape
    print(f"[predict] shape: ({N}, {H}, {Q})", flush=True)

    # ── metadata per window ───────────────────────────────────────────────
    idx = test_ds.decoded_index.copy()
    print(f"[index] columns: {list(idx.columns)}", flush=True)
    print(f"[index] head:\n{idx.head()}", flush=True)

    t2d = prepared.drop_duplicates("time_idx").set_index("time_idx")["date"].to_dict()

    # Resolve forecast date from decoded_index columns
    # time_idx_first_prediction = first decoder step; last encoder step = that - 1
    if "time_idx_first_prediction" in idx.columns:
        idx["fc_tidx"] = idx["time_idx_first_prediction"].values - 1
        idx["fc_date"] = idx["fc_tidx"].map(t2d)
        print(f"[index] using time_idx_first_prediction; fc_tidx range: "
              f"{idx['fc_tidx'].min()} .. {idx['fc_tidx'].max()}")
    elif "time_idx" in idx.columns:
        idx["fc_tidx"] = idx["time_idx"].values + config.max_encoder_length - 1
        idx["fc_date"] = idx["fc_tidx"].map(t2d)
    else:
        print("[WARN] no usable time_idx column in decoded_index, using fallback")
        idx["fc_tidx"] = np.arange(len(idx))
        idx["fc_date"] = idx["fc_tidx"]

    # Resolve company_id
    if "company_id" not in idx.columns:
        print("[WARN] company_id not in decoded_index")
        idx["company_id"] = "unknown"

    # Map sector, regime, liquidity
    stock_meta = prepared.drop_duplicates("company_id").set_index("company_id")

    if "sector" in stock_meta.columns:
        idx["sector"] = idx["company_id"].map(stock_meta["sector"]).fillna("Unknown")
    else:
        idx["sector"] = "Unknown"

    # Regime per (company, forecast_tidx)
    if "market_regime" in prepared.columns and "fc_tidx" in idx.columns:
        regime_lkp = (prepared.drop_duplicates(["company_id", "time_idx"])
                      .set_index(["company_id", "time_idx"])["market_regime"])
        idx["regime"] = [
            regime_lkp.get((c, t), "unknown")
            for c, t in zip(idx["company_id"], idx["fc_tidx"])
        ]
    else:
        idx["regime"] = "unknown"

    # Liquidity tercile from mean daily volume
    vol = prepared.groupby("company_id")["volume"].mean()
    vol_t = pd.qcut(vol, 3, labels=["low", "mid", "high"])
    idx["liq"] = idx["company_id"].map(vol_t).astype(str).replace("nan", "unknown")

    # Pilot-comparable: >= 1000 daily rows (≈ 200 K minute rows)
    nrows = prepared.groupby("company_id").size()
    pilot_ok = set(nrows[nrows >= 1000].index)
    idx["pilot_ok"] = idx["company_id"].isin(pilot_ok)
    n_pilot_ok_stocks = idx.loc[idx["pilot_ok"], "company_id"].nunique()
    print(f"[liq] pilot-comparable stocks: {n_pilot_ok_stocks}", flush=True)

    # Convenience: compute returns for every window
    def returns(step):
        pr = (pred[:, step, mid] - naive[:, step]) / (naive[:, step] + 1e-9)
        ar = (actual[:, step]    - naive[:, step]) / (naive[:, step] + 1e-9)
        return pr, ar

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION A — RANKING PERFORMANCE
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  A. RANKING PERFORMANCE")
    print("=" * 90, flush=True)

    ranking = {}
    for h in range(1, H + 1):
        pr, ar = returns(h - 1)
        idf = ic_per_date(pr, ar, idx["fc_date"])
        s = ic_stats(idf)
        d = decile_stats(pr, ar, idx["fc_date"].values) if h in HEADLINE else None

        # Demeaning
        df_dm = pd.DataFrame({"p": pr, "a": ar, "d": idx["fc_date"].values})
        dm_p = df_dm.groupby("d")["p"].transform(lambda x: x - x.mean())
        dm_a = df_dm.groupby("d")["a"].transform(lambda x: x - x.mean())
        raw_bias = float(np.mean(pr) - np.mean(ar))
        dm_bias  = float(dm_p.mean() - dm_a.mean())
        demean = dict(raw_bias_pct=raw_bias * 100, demeaned_bias_pct=dm_bias * 100,
                      reduction_pct=(1 - abs(dm_bias)/(abs(raw_bias)+1e-12)) * 100)

        ranking[f"h{h}"] = {**s, "deciles": d, "demeaning": demean}

        if h in HEADLINE and s["ic_mean"] is not None:
            ls_str = f"L/S={d['ls_spread_pct']:+.3f}%" if d and d["ls_spread_pct"] else "L/S=n/a"
            lsp_str = f"L/S>0={d['ls_pos_pct']:.1f}%" if d and d["ls_pos_pct"] else ""
            print(f"\n  h{h}:  IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  "
                  f"t={s['t_stat']:+.3f}  IC>0={s['pct_positive']:.1f}%  "
                  f"{ls_str}  {lsp_str}")
            if d and d["decile_pct"]:
                d10, d1 = d["decile_pct"].get("d10"), d["decile_pct"].get("d1")
                if d10 is not None and d1 is not None:
                    print(f"        top10={d10:+.3f}%  bot10={d1:+.3f}%")
            print(f"        raw_bias={demean['raw_bias_pct']:+.4f}%  "
                  f"demeaned={demean['demeaned_bias_pct']:+.4f}%  "
                  f"reduction={demean['reduction_pct']:.1f}%")

    print("\n  Full 10-horizon IC table:")
    print(f"  {'h':>3} {'IC':>8} {'IR':>8} {'t':>8} {'IC>0':>6}")
    for h in range(1, H + 1):
        r = ranking[f"h{h}"]
        if r["ic_mean"] is not None:
            print(f"  {h:>3} {r['ic_mean']:>+8.4f} {r['ic_ir']:>+8.4f} "
                  f"{r['t_stat']:>+8.3f} {r['pct_positive']:>5.1f}%")

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION C — REGIME ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  C. REGIME ANALYSIS")
    print("=" * 90, flush=True)

    regime_report = {}
    for h in HEADLINE:
        pr, ar = returns(h - 1)
        df_r = pd.DataFrame({"p": pr, "a": ar, "d": idx["fc_date"].values,
                              "r": idx["regime"].values})
        by_regime = {}
        for rv, rg in df_r.groupby("r"):
            idf = ic_per_date(rg["p"], rg["a"], rg["d"])
            by_regime[str(rv)] = ic_stats(idf)
        regime_report[f"h{h}"] = by_regime
        print(f"\n  h{h}:")
        for rv in sorted(by_regime):
            s = by_regime[rv]
            if s["ic_mean"] is not None:
                print(f"    {rv:20s}: IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  "
                      f"t={s['t_stat']:+.3f}  n={s['n_dates']}")

    # ── volatility regimes ──
    # Classify test windows into low/high vol using rolling_volatility median
    if "rolling_volatility" in test_f.columns:
        vol_median = test_f["rolling_volatility"].median()
        vol_by_co_time = (test_f.drop_duplicates(["company_id", "time_idx"])
                          .set_index(["company_id", "time_idx"])["rolling_volatility"])
        idx["vol_regime"] = [
            "high_vol" if vol_by_co_time.get((c, t), vol_median) > vol_median else "low_vol"
            for c, t in zip(idx["company_id"], idx["fc_tidx"])
        ]
    else:
        idx["vol_regime"] = "unknown"

    vol_regime_report = {}
    for h in HEADLINE:
        pr, ar = returns(h - 1)
        df_v = pd.DataFrame({"p": pr, "a": ar, "d": idx["fc_date"].values,
                              "v": idx["vol_regime"].values})
        by_vol = {}
        for vv, vg in df_v.groupby("v"):
            idf = ic_per_date(vg["p"], vg["a"], vg["d"])
            by_vol[str(vv)] = ic_stats(idf)
        vol_regime_report[f"h{h}"] = by_vol
        print(f"\n  h{h} (volatility):")
        for vv in sorted(by_vol):
            s = by_vol[vv]
            if s["ic_mean"] is not None:
                print(f"    {vv:20s}: IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  "
                      f"n={s['n_dates']}")

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION D — LIQUIDITY ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  D. LIQUIDITY ANALYSIS")
    print("=" * 90, flush=True)

    liq_report = {}
    for h in HEADLINE:
        pr, ar = returns(h - 1)
        by_liq = {}
        for lv, lg in pd.DataFrame({"p": pr, "a": ar, "d": idx["fc_date"].values,
                                     "l": idx["liq"].values}).groupby("l"):
            idf = ic_per_date(lg["p"], lg["a"], lg["d"])
            by_liq[str(lv)] = ic_stats(idf)

        # Pilot-comparable
        mask = idx["pilot_ok"].values
        if mask.sum() > 0:
            idf = ic_per_date(pd.Series(pr[mask]), pd.Series(ar[mask]),
                              idx.loc[mask, "fc_date"])
            pc = ic_stats(idf)
            pc["n_stocks"] = int(idx.loc[mask, "company_id"].nunique())
            by_liq["pilot_comparable"] = pc

        liq_report[f"h{h}"] = by_liq
        print(f"\n  h{h}:")
        for lv in sorted(by_liq):
            s = by_liq[lv]
            if s["ic_mean"] is not None:
                ns = f"  stocks={s['n_stocks']}" if "n_stocks" in s else ""
                print(f"    {lv:20s}: IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  "
                      f"t={s['t_stat']:+.3f}  n={s['n_dates']}{ns}")

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION E — SECTOR ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  E. SECTOR ANALYSIS")
    print("=" * 90, flush=True)

    n_unknown_stocks = int((idx.drop_duplicates("company_id")["sector"] == "Unknown").sum())
    total_stocks = int(idx["company_id"].nunique())

    sector_report = {}
    for h in HEADLINE:
        pr, ar = returns(h - 1)
        overall = ic_stats(ic_per_date(pr, ar, idx["fc_date"]))
        sn      = ic_stats(sector_neutral_ic(pr, ar, idx["fc_date"], idx["sector"]))

        # Per-sector IC
        by_sec = {}
        for sv, sg in pd.DataFrame({"p": pr, "a": ar, "d": idx["fc_date"].values,
                                     "s": idx["sector"].values}).groupby("s"):
            idf = ic_per_date(sg["p"], sg["a"], sg["d"], min_stocks=5)
            by_sec[str(sv)] = ic_stats(idf)

        sector_report[f"h{h}"] = dict(
            overall=overall, sector_neutral=sn, by_sector=by_sec,
            total_stocks=total_stocks, unknown_sector_stocks=n_unknown_stocks,
        )
        print(f"\n  h{h}:")
        print(f"    overall IC:          {overall['ic_mean']:+.4f}  IR={overall['ic_ir']:+.4f}")
        print(f"    sector-neutral IC:   {sn['ic_mean']:+.4f}  IR={sn['ic_ir']:+.4f}")
        print(f"    stocks: {total_stocks} total, {n_unknown_stocks} Unknown-sector")
        if by_sec:
            print(f"    by sector:")
            for sv in sorted(by_sec):
                s = by_sec[sv]
                if s["ic_mean"] is not None and s["n_dates"] >= 5:
                    print(f"      {sv:25s}: IC={s['ic_mean']:+.4f}  n={s['n_dates']}")

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION F — FORECAST QUALITY
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  F. FORECAST QUALITY")
    print("=" * 90, flush=True)

    crossings = quantile_crossing_metrics(pred, quantiles)
    strict    = horizon_metrics(pred, actual, naive, quantiles, neutral_band=0.0)

    # AUC + Brier per headline horizon
    auc_brier = {}
    for h in HEADLINE:
        s = h - 1
        act_up = (actual[:, s] > naive[:, s]).astype(int)
        score  = pred[:, s, mid] - naive[:, s]
        hm = {}
        if HAS_SKLEARN and len(np.unique(act_up)) > 1:
            hm["auc"] = float(roc_auc_score(act_up, score))
            probs = np.array([prob_up_from_quantiles(pred[i, s, :], naive[i, s], quantiles)
                              for i in range(N)])
            hm["brier"] = float(brier_score_loss(act_up, np.clip(probs, 0, 1)))
        else:
            hm["auc"] = hm["brier"] = None
        auc_brier[f"h{h}"] = hm

    # Median forecast (what the model predicts on average)
    median_forecast_report = {}
    for h in HEADLINE:
        s = h - 1
        pred_med = pred[:, s, mid]
        naive_v  = naive[:, s]
        median_forecast_report[f"h{h}"] = {
            "mean_predicted_price": float(np.mean(pred_med)),
            "mean_actual_price": float(np.mean(actual[:, s])),
            "mean_naive_price": float(np.mean(naive_v)),
            "mean_predicted_return_pct": float(np.mean((pred_med - naive_v) / (naive_v + 1e-9)) * 100),
            "mean_actual_return_pct": float(np.mean((actual[:, s] - naive_v) / (naive_v + 1e-9)) * 100),
        }

    forecast_report = dict(crossings=crossings, by_horizon=strict,
                           auc_brier=auc_brier, median_forecast=median_forecast_report)

    print(f"\n  {'h':>3} {'MAE':>10} {'nMAE':>10} {'impr%':>7} {'RMSE':>10} {'nRMSE':>10} "
          f"{'impr%':>7} {'cov80':>7} {'calE':>7} {'dir':>7} {'AUC':>7} {'Brier':>7}")
    for row in strict:
        h = row["horizon"]
        if h not in HEADLINE:
            continue
        ab = auc_brier.get(f"h{h}", {})
        auc_s = f"{ab['auc']:.4f}" if ab.get("auc") is not None else "  n/a"
        bri_s = f"{ab['brier']:.4f}" if ab.get("brier") is not None else "  n/a"
        mi = row["mae_improvement_vs_naive"] or 0
        ri = row["rmse_improvement_vs_naive"] or 0
        print(f"  {h:>3} {row['mae']:>10.2f} {row['naive_mae']:>10.2f} {mi*100:>+6.2f}% "
              f"{row['rmse']:>10.2f} {row['naive_rmse']:>10.2f} {ri*100:>+6.2f}% "
              f"{row['interval_80_coverage']:>7.4f} {row['interval_80_calibration_error']:>7.4f} "
              f"{row['directional_accuracy']:>7.4f} {auc_s:>7} {bri_s:>7}")

    print(f"\n  quantile crossings (pre-sort): {crossings['crossing_rate']:.4%}")
    print(f"  forecasts with >=1 crossing:   {crossings['forecasts_with_any_crossing']:.4%}")
    print(f"  sorting changes median in:     {crossings['median_forecast_change_rate']:.4%}")

    for h in HEADLINE:
        mf = median_forecast_report[f"h{h}"]
        print(f"\n  h{h} median forecast: pred_ret={mf['mean_predicted_return_pct']:+.4f}%  "
              f"actual_ret={mf['mean_actual_return_pct']:+.4f}%")

    # ══════════════════════════════════════════════════════════════════════
    #  SECTION G — EPOCH-0 DIAGNOSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  G. EPOCH-0 DIAGNOSIS")
    print("=" * 90, flush=True)

    # G1: checkpoint metadata
    ckpt_raw = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    ckpt_epoch = ckpt_raw.get("epoch", "not found")
    ckpt_step  = ckpt_raw.get("global_step", "not found")
    print(f"\n  G1. Best checkpoint metadata:")
    print(f"      epoch:       {ckpt_epoch}")
    print(f"      global_step: {ckpt_step}")

    # G2: last.ckpt
    last_path = Path("/app/artifacts_250/last.ckpt")
    if last_path.exists():
        last_raw = torch.load(str(last_path), map_location="cpu", weights_only=False)
        print(f"\n  G2. last.ckpt:")
        print(f"      epoch:       {last_raw.get('epoch', '?')}")
        print(f"      global_step: {last_raw.get('global_step', '?')}")
    else:
        print(f"\n  G2. last.ckpt: not found")

    # G3: loss function
    loss_fn = model.loss
    print(f"\n  G3. Loss function: {type(loss_fn).__name__}")
    print(f"      quantiles: {quantiles}")
    print(f"      reduction: {getattr(loss_fn, 'reduction', 'n/a')}")

    # G4: target distributions
    print(f"\n  G4. Close-price distributions:")
    for name, vals in [("train", train_f["close"].values),
                       ("val",   val_f["close"].values),
                       ("test",  test_f["close"].values)]:
        print(f"      {name:5s}: mean={np.mean(vals):>9.1f}  std={np.std(vals):>9.1f}  "
              f"med={np.median(vals):>9.1f}  range=[{np.min(vals):.0f}, {np.max(vals):.0f}]")

    # G5: price range ratio
    sp = prepared.groupby("company_id")["close"].agg(["mean", "std", "min", "max"])
    print(f"\n  G5. Per-stock price ranges:")
    print(f"      cheapest mean:  {sp['mean'].min():.1f}")
    print(f"      costliest mean: {sp['mean'].max():.1f}")
    print(f"      ratio:          {sp['mean'].max()/sp['mean'].min():.0f}x")

    # G6: per-stock MSE (test, h10)
    sq_err = (pred[:, -1, mid] - actual[:, -1]) ** 2
    ps = pd.DataFrame({"cid": idx["company_id"].values, "se": sq_err,
                        "price": naive[:, -1]})
    ps_agg = ps.groupby("cid").agg(mse=("se", "mean"), px=("price", "mean"),
                                    n=("se", "count")).sort_values("mse", ascending=False)
    print(f"\n  G6. Per-stock test MSE (h10):")
    print(f"      top-5 MSE contributors:")
    for cid, r in ps_agg.head(5).iterrows():
        print(f"        {cid:25s}: MSE={r['mse']:>12.1f}  price≈{r['px']:>8.0f}  n={int(r['n'])}")
    print(f"      bottom-5:")
    for cid, r in ps_agg.tail(5).iterrows():
        print(f"        {cid:25s}: MSE={r['mse']:>12.1f}  price≈{r['px']:>8.0f}  n={int(r['n'])}")

    # G7: correlation(price, MSE)
    price_mse_corr = float(ps_agg[["mse", "px"]].corr().iloc[0, 1])
    print(f"\n  G7. corr(mean_price, MSE): {price_mse_corr:+.4f}")
    if abs(price_mse_corr) > 0.5:
        print("      → expensive stocks dominate loss; val_loss is NOT directly comparable")

    # G8: per-stock RETURN MSE (price-normalized)
    ret_sq_err = ((pred[:, -1, mid] - actual[:, -1]) / (naive[:, -1] + 1e-9)) ** 2
    ps_ret = pd.DataFrame({"cid": idx["company_id"].values, "rse": ret_sq_err,
                            "price": naive[:, -1]})
    ps_ret_agg = ps_ret.groupby("cid").agg(
        ret_mse=("rse", "mean"), px=("price", "mean")).sort_values("ret_mse", ascending=False)
    ret_price_corr = float(ps_ret_agg[["ret_mse", "px"]].corr().iloc[0, 1])
    print(f"\n  G8. Return-normalized MSE:")
    print(f"      corr(price, return_MSE): {ret_price_corr:+.4f}")
    print(f"      top-3 return MSE:")
    for cid, r in ps_ret_agg.head(3).iterrows():
        print(f"        {cid:25s}: ret_MSE={r['ret_mse']:.6f}  price≈{r['px']:>8.0f}")

    # G9: manual pinball loss on validation set
    print(f"\n  G9. Manual val_loss verification:", flush=True)
    print(f"      predicting on val set ...", flush=True)
    with torch.no_grad():
        vr = model.predict(val_ldr, mode="quantiles", return_x=True)
    vp = to_np(vr.output if hasattr(vr, "output") else vr[0]).astype("f8")
    va = to_np((vr.x if hasattr(vr, "x") else vr[1])["decoder_target"]).astype("f8")

    total_pb = 0.0
    n_elem = 0
    for qi, q in enumerate(quantiles):
        err = va - vp[:, :, qi]
        pb = np.where(err >= 0, q * err, (q - 1) * err)
        total_pb += pb.sum()
        n_elem += pb.size
    mean_pb = total_pb / n_elem
    sum_pb  = total_pb
    per_sample_pb = total_pb / len(va)

    print(f"      manual MEAN pinball:       {mean_pb:.4f}")
    print(f"      manual SUM pinball:        {sum_pb:.2f}")
    print(f"      manual per-sample pinball: {per_sample_pb:.4f}")
    print(f"      reported val_loss:         1629.0")
    print(f"      val windows: {len(val_ds):,}  elements: {n_elem:,}")

    # G10: GroupNormalizer
    ds_params = model.dataset_parameters
    norm_info = {}
    if ds_params:
        tn = ds_params.get("target_normalizer")
        if tn:
            norm_info["type"] = type(tn).__name__
            for attr in ("groups", "center", "transformation", "method", "scale_by_group"):
                if hasattr(tn, attr):
                    norm_info[attr] = str(getattr(tn, attr))
            print(f"\n  G10. GroupNormalizer:")
            for k, v in norm_info.items():
                print(f"       {k}: {v}")
        else:
            print(f"\n  G10. No target_normalizer in dataset_parameters")
    else:
        print(f"\n  G10. No dataset_parameters in checkpoint")

    # G11: train vs val return distributions (to check if different market periods)
    train_rets = train_f.groupby("company_id")["close_return"].mean()
    val_rets = val_f.groupby("company_id")["close_return"].mean()
    test_rets = test_f.groupby("company_id")["close_return"].mean()
    print(f"\n  G11. Mean daily return by split:")
    print(f"       train: {train_rets.mean()*100:+.4f}%")
    print(f"       val:   {val_rets.mean()*100:+.4f}%")
    print(f"       test:  {test_rets.mean()*100:+.4f}%")

    diagnosis = dict(
        ckpt_epoch=ckpt_epoch, ckpt_step=ckpt_step,
        loss_type=type(loss_fn).__name__,
        loss_reduction=str(getattr(loss_fn, "reduction", "n/a")),
        train_close_mean=float(np.mean(train_f["close"])),
        val_close_mean=float(np.mean(val_f["close"])),
        test_close_mean=float(np.mean(test_f["close"])),
        price_mse_corr=price_mse_corr,
        ret_price_corr=ret_price_corr,
        manual_mean_pinball=float(mean_pb),
        manual_sum_pinball=float(sum_pb),
        manual_per_sample_pinball=float(per_sample_pb),
        val_windows=len(val_ds),
        normalizer=norm_info,
        cheapest_stock_mean=float(sp["mean"].min()),
        costliest_stock_mean=float(sp["mean"].max()),
        price_ratio=float(sp["mean"].max() / sp["mean"].min()),
        train_mean_return_pct=float(train_rets.mean() * 100),
        val_mean_return_pct=float(val_rets.mean() * 100),
        test_mean_return_pct=float(test_rets.mean() * 100),
    )

    # ══════════════════════════════════════════════════════════════════════
    #  ASSEMBLE + SAVE
    # ══════════════════════════════════════════════════════════════════════
    report = dict(
        checkpoint=str(CKPT),
        test_windows=len(test_ds),
        test_range=split["date_ranges"]["test"],
        companies=int(test_f["company_id"].nunique()),
        quantiles=quantiles,
        section_a_ranking=ranking,
        section_c_regime=regime_report,
        section_c_vol_regime=vol_regime_report,
        section_d_liquidity=liq_report,
        section_e_sector=sector_report,
        section_f_forecast=forecast_report,
        section_g_diagnosis=diagnosis,
        pilot_80_benchmarks=dict(
            h10_ic=0.0901, h10_ic_ir=0.414, h10_t_stat=4.43,
            h10_ls_spread_pct=8.996, h10_ls_pos_pct=78.1,
        ),
    )

    OUTPUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n{'='*90}")
    print(f"  REPORT SAVED: {OUTPUT}")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
