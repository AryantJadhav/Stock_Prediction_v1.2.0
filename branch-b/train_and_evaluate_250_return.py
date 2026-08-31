#!/usr/bin/env python3
"""Isolated 250-Stock Return-Target Experiment & Comprehensive Evaluation.

Runs inside Docker:
    docker run --gpus all --rm -v "D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b:/app" branch-b:local python /app/train_and_evaluate_250_return.py

Does NOT modify production branch_b code, existing checkpoints, or 80/250 price artifacts.
"""

import json
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss

from branch_b.config import DailyConfig, ModelConfig
from branch_b.daily import (
    daily_categorical_manifest, filter_sufficient_history,
    make_daily_encoders, prepare_daily_frame,
    DAILY_STATIC_CATEGORICALS, DAILY_KNOWN_CATEGORICALS,
    DAILY_UNKNOWN_CATEGORICALS, DAILY_KNOWN_REALS, DAILY_GROUP_IDS
)
from branch_b.train_daily import purged_splits
from branch_b.evaluate import horizon_metrics, quantile_crossing_metrics

try:
    from sklearn.metrics import roc_auc_score, brier_score_loss
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def to_np(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

def ic_per_date(pred_ret, actual_ret, dates, min_stocks=10):
    df = pd.DataFrame({
        "p": pred_ret.values if hasattr(pred_ret, "values") else pred_ret,
        "a": actual_ret.values if hasattr(actual_ret, "values") else actual_ret,
        "d": dates.values if hasattr(dates, "values") else dates
    })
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
        return dict(ic_mean=None, ic_std=None, ic_ir=None, t_stat=None, pct_positive=None, n_dates=0)
    ic = ic_df["ic"]
    m, s = float(ic.mean()), float(ic.std())
    ir = m / (s + 1e-12)
    return dict(
        ic_mean=m, ic_std=s, ic_ir=ir,
        t_stat=ir * np.sqrt(len(ic)),
        pct_positive=float((ic > 0).mean() * 100),
        n_dates=len(ic)
    )

def decile_stats(pred_ret, actual_ret, dates, nq=10, min_stocks=20):
    df = pd.DataFrame({"p": np.asarray(pred_ret), "a": np.asarray(actual_ret), "d": np.asarray(dates)})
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
        decile_pct={f"d{i}": float(np.mean(buckets[i]) * 100) if buckets[i] else None for i in range(1, nq + 1)},
        ls_spread_pct=float(np.mean(ls) * 100) if ls else None,
        ls_std_pct=float(np.std(ls) * 100) if ls else None,
        ls_pos_pct=float(sum(s > 0 for s in ls) / nd * 100) if nd else None,
        n_dates=nd,
    )

# ═══════════════════════════════════════════════════════════════════════════
#  MAIN EXPERIMENT EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

def main():
    SEED = 42
    pl.seed_everything(SEED, workers=True)

    EXP_DIR = Path("/app/artifacts_250_return_target")
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    CKPT_PATH   = EXP_DIR / "model_250_return.ckpt"
    SUMMARY_PATH = EXP_DIR / "training_summary_return.json"
    EVAL_JSON    = EXP_DIR / "eval_250_return_full.json"
    REPORT_MD    = EXP_DIR / "RETURN_TARGET_EXPERIMENT_250.md"

    CORPUS_PATH  = Path("/app/data/corpus_250.parquet")
    PILOT_SEL    = Path("/app/artifacts/pilot_selection.json")
    PRICE_250_JSON = Path("/app/artifacts_250/eval_250_full.json")

    print("=" * 90)
    print("  BRANCH B — ISOLATED 250-STOCK RETURN-TARGET EXPERIMENT")
    print(f"  Random Seed: {SEED}  |  Artifacts Dir: {EXP_DIR}")
    print("=" * 90, flush=True)

    # 1. Load Data & Prepare Splits
    config = DailyConfig(parquet_path=CORPUS_PATH)
    frame = pd.read_parquet(CORPUS_PATH)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)
    train_f, val_f, test_f, split = purged_splits(prepared, config, embargo_days=5)

    encoders = make_daily_encoders(daily_categorical_manifest(prepared))

    obs_reals = [
        "open", "high", "low", "close", "volume",
        "rolling_volatility", "trend_strength",
        "rsi", "macd", "macd_signal", "macd_histogram",
        "gap_return", "true_range",
        "market_proxy_return", "sector_return", "relative_return",
        "cross_section_breadth", "sector_breadth",
    ]

    # Target is "close_return" (1-day daily return)
    # Normalizer: GroupNormalizer with scale_by_group=False, center=True, transformation=None
    # This globally centers return data around 0.0 with NO per-group scale factor and NO softplus log distortion!
    target_norm = GroupNormalizer(groups=["company_id"], scale_by_group=False, center=True, transformation=None)

    train_ds = TimeSeriesDataSet(
        train_f, time_idx="time_idx", target="close_return",
        group_ids=["company_id"],
        min_encoder_length=config.max_encoder_length,
        max_encoder_length=config.max_encoder_length,
        min_prediction_length=config.max_prediction_length,
        max_prediction_length=config.max_prediction_length,
        static_categoricals=DAILY_STATIC_CATEGORICALS,
        time_varying_known_categoricals=DAILY_KNOWN_CATEGORICALS,
        time_varying_known_reals=DAILY_KNOWN_REALS,
        time_varying_unknown_reals=obs_reals,
        time_varying_unknown_categoricals=DAILY_UNKNOWN_CATEGORICALS,
        target_normalizer=target_norm,
        categorical_encoders=encoders,
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    val_ds = TimeSeriesDataSet.from_dataset(train_ds, val_f, stop_randomization=True)
    test_ds = TimeSeriesDataSet.from_dataset(train_ds, test_f, stop_randomization=True)

    train_loader = train_ds.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_loader   = val_ds.to_dataloader(train=False, batch_size=64, num_workers=0)
    test_loader  = test_ds.to_dataloader(train=False, batch_size=64, num_workers=0)

    print(f"[data] train_windows={len(train_ds):,}  val_windows={len(val_ds):,}  test_windows={len(test_ds):,}", flush=True)

    # 2. Build TFT Model Architecture (Identical Hyperparameters)
    model_cfg = ModelConfig()
    quantiles = list(model_cfg.quantiles)
    mid_idx = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))

    tft = TemporalFusionTransformer.from_dataset(
        train_ds,
        hidden_size=model_cfg.hidden_size,
        attention_head_size=model_cfg.attention_head_size,
        dropout=model_cfg.dropout,
        loss=QuantileLoss(quantiles),
        learning_rate=model_cfg.learning_rate,
        optimizer="adam",
        reduce_on_plateau_patience=4,
    )

    # Custom Loss History Logger Callback
    class LossTracker(pl.Callback):
        def __init__(self):
            self.history = []
        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            t_loss = trainer.callback_metrics.get("train_loss_epoch")
            v_loss = trainer.callback_metrics.get("val_loss")
            self.history.append({
                "epoch": trainer.current_epoch,
                "train_loss": float(t_loss) if t_loss is not None else None,
                "val_loss": float(v_loss) if v_loss is not None else None
            })

    loss_tracker = LossTracker()
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(EXP_DIR),
        filename="model_250_return",
        monitor="val_loss",
        mode="min",
        save_top_k=1
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-5,
        patience=5,
        mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=40,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[loss_tracker, checkpoint_callback, early_stop_callback],
        enable_progress_bar=True,
        logger=True,
    )

    print("[train] Beginning Return Target TFT training ...", flush=True)
    t0 = time.time()
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    training_duration = time.time() - t0
    print(f"[train] Training finished in {training_duration:.1f} seconds.", flush=True)

    best_epoch = checkpoint_callback.best_model_path
    best_score = float(checkpoint_callback.best_model_score.cpu().numpy()) if checkpoint_callback.best_model_score is not None else None

    # Epoch 0 analysis details
    loss_curve = loss_tracker.history
    print(f"[train] Best checkpoint saved to: {checkpoint_callback.best_model_path}")
    print(f"[train] Best val_loss: {best_score:.6f}")
    print(f"[train] Loss curve summary:")
    for row in loss_curve:
        print(f"        Epoch {row['epoch']:2d}: train_loss={row['train_loss']}  val_loss={row['val_loss']}")

    training_summary = {
        "checkpoint": str(CKPT_PATH),
        "seed": SEED,
        "training_duration_seconds": training_duration,
        "best_model_path": checkpoint_callback.best_model_path,
        "best_val_loss": best_score,
        "best_epoch_number": [r["epoch"] for r in loss_curve if r["val_loss"] == best_score][0] if best_score else 0,
        "epoch_0_best": bool([r["epoch"] for r in loss_curve if r["val_loss"] == best_score][0] == 0 if best_score else False),
        "loss_curve": loss_curve,
        "dataset": {
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "test_windows": len(test_ds),
            "stocks": int(prepared["company_id"].nunique()),
        }
    }
    SUMMARY_PATH.write_text(json.dumps(training_summary, indent=2, default=str), encoding="utf-8")

    # ══════════════════════════════════════════════════════════════════════
    # 3. EVALUATION ON UNTOUCHED TEST SET
    # ══════════════════════════════════════════════════════════════════════
    print("\n[evaluate] Loading best checkpoint for out-of-sample test evaluation ...", flush=True)
    best_model = TemporalFusionTransformer.load_from_checkpoint(checkpoint_callback.best_model_path, map_location="cpu").eval()

    with torch.no_grad():
        res = best_model.predict(test_loader, mode="quantiles", return_x=True)

    pred = to_np(res.output if hasattr(res, "output") else res[0]).astype("f8")  # shape (N, 10, Q)
    x = res.x if hasattr(res, "x") else res[1]
    actual_step = to_np(x["decoder_target"]).astype("f8")  # shape (N, 10) - actual 1-day step returns

    N, H, Q = pred.shape
    print(f"[evaluate] Test predictions shape: ({N}, {H}, {Q})", flush=True)

    # Reconstruct cumulative horizon returns
    # Step predictions r_k at decoder step k -> cumulative predicted return R_h = sum(r_k for k=1..h)
    # Actual cumulative return R_h = (Close(t+h) - Close(t)) / Close(t)
    idx = test_ds.decoded_index.copy()
    t2d = prepared.drop_duplicates("time_idx").set_index("time_idx")["date"].to_dict()
    if "time_idx_first_prediction" in idx.columns:
        idx["fc_tidx"] = idx["time_idx_first_prediction"].values - 1
    else:
        idx["fc_tidx"] = idx["time_idx"].values + config.max_encoder_length - 1
    idx["fc_date"] = idx["fc_tidx"].map(t2d)

    # Actual price matrix for exact return calculation
    # Reconstruct exact actual cumulative returns using test_f close price
    test_close_dict = (test_f.drop_duplicates(["company_id", "time_idx"])
                       .set_index(["company_id", "time_idx"])["close"].to_dict())

    # Map sector, regime, volume tercile, pilot stock
    stock_vol = prepared.groupby("company_id")["volume"].mean()
    stock_sector = prepared.drop_duplicates("company_id").set_index("company_id")["sector"].fillna("Unknown")
    stock_volatility = prepared.groupby("company_id")["rolling_volatility"].mean()
    vol_terciles = pd.qcut(stock_vol, 3, labels=["low", "mid", "high"])

    idx["volume_tercile"] = idx["company_id"].map(vol_terciles).astype(str)
    idx["sector"] = idx["company_id"].map(stock_sector)
    idx["volatility"] = idx["company_id"].map(stock_volatility)

    # Pilot stock set
    pilot_symbols = set()
    if PILOT_SEL.exists():
        ps_data = json.loads(PILOT_SEL.read_text())
        for item in ps_data.get("selected", []):
            if item.get("table"):
                pilot_symbols.add(item["table"])
    idx["is_pilot"] = idx["company_id"].isin(pilot_symbols)

    # Market regime mapping
    if "market_regime" in prepared.columns:
        regime_lkp = (prepared.drop_duplicates(["company_id", "time_idx"])
                      .set_index(["company_id", "time_idx"])["market_regime"])
        idx["regime"] = [regime_lkp.get((c, t), "unknown") for c, t in zip(idx["company_id"], idx["fc_tidx"])]
    else:
        idx["regime"] = "unknown"

    # Compute predicted cumulative return for each horizon h (1 to 10)
    # pred[:, :h, mid_idx] represents predicted step returns for steps 1..h
    # Summing step returns yields cumulative predicted return
    pred_cum_return = np.cumsum(pred[:, :, mid_idx], axis=1)  # shape (N, 10)

    # Actual cumulative returns: sum actual step returns or exact price ratio
    actual_cum_return = np.zeros((N, H), dtype="f8")
    for row_i, (cid, tidx) in enumerate(zip(idx["company_id"], idx["fc_tidx"])):
        p0 = test_close_dict.get((cid, tidx))
        for h in range(1, 11):
            p_h = test_close_dict.get((cid, tidx + h))
            if p0 is not None and p_h is not None and p0 > 0:
                actual_cum_return[row_i, h - 1] = (p_h - p0) / p0
            else:
                actual_cum_return[row_i, h - 1] = np.sum(actual_step[row_i, :h])

    HEADLINE = [1, 2, 5, 10]
    ranking_report = {}

    print("\n" + "=" * 90)
    print("  PRIMARY EVALUATION — CROSS-SECTIONAL RANKING (RETURN TARGET)")
    print("=" * 90)

    for h in range(1, H + 1):
        pr_raw = pred_cum_return[:, h - 1]
        ar_raw = actual_cum_return[:, h - 1]

        # Raw predicted return IC
        df_raw = pd.DataFrame({"p": pr_raw, "a": ar_raw, "d": idx["fc_date"].values})
        raw_ic_df = ic_per_date(df_raw["p"], df_raw["a"], df_raw["d"])
        raw_stats = ic_stats(raw_ic_df)
        raw_deciles = decile_stats(pr_raw, ar_raw, idx["fc_date"].values) if h in HEADLINE else None

        # Demeaned predicted return IC (subtract cross-sectional daily mean prediction)
        df_dm = df_raw.copy()
        df_dm["p_dm"] = df_dm.groupby("d")["p"].transform(lambda x: x - x.mean())
        dm_ic_df = ic_per_date(df_dm["p_dm"], df_dm["a"], df_dm["d"])
        dm_stats = ic_stats(dm_ic_df)

        raw_bias = float(np.mean(pr_raw) - np.mean(ar_raw))
        dm_bias  = float(np.mean(df_dm["p_dm"]) - np.mean(ar_raw))

        ranking_report[f"h{h}"] = {
            "raw": {**raw_stats, "deciles": raw_deciles},
            "demeaned": dm_stats,
            "bias": {"raw_bias_pct": raw_bias * 100, "demeaned_bias_pct": dm_bias * 100}
        }

        if h in HEADLINE:
            s = raw_stats
            d = raw_deciles
            ls_s = f"L/S={d['ls_spread_pct']:+.3f}%" if d and d["ls_spread_pct"] is not None else "L/S=n/a"
            print(f"  h{h:2d}:  IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  t={s['t_stat']:+.3f}  "
                  f"IC>0={s['pct_positive']:.1f}%  {ls_s}  bias={raw_bias*100:+.3f}%")

    # 4. Attribution Controls (Subgroup & Regime Breakdown)
    print("\n" + "=" * 90)
    print("  ATTRIBUTION CONTROLS & SUBGROUP ANALYSIS")
    print("=" * 90)

    # Subgroups for h10
    h10_idx = 9
    p10 = pred_cum_return[:, h10_idx]
    a10 = actual_cum_return[:, h10_idx]
    dates10 = idx["fc_date"].values

    eval_sub_df = pd.DataFrame({
        "p": p10, "a": a10, "d": dates10,
        "vol_tercile": idx["volume_tercile"].values,
        "sector": idx["sector"].values,
        "regime": idx["regime"].values,
        "is_pilot": idx["is_pilot"].values,
    })

    subgroup_report = {}
    
    # Volume Terciles
    for v_tier in ["high", "mid", "low"]:
        gdf = eval_sub_df[eval_sub_df["vol_tercile"] == v_tier]
        s = ic_stats(ic_per_date(gdf["p"], gdf["a"], gdf["d"]))
        subgroup_report[f"tercile_{v_tier}"] = s
        print(f"  Liquidity {v_tier:5s}:  IC={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  t={s['t_stat']:+.3f}  IC>0={s['pct_positive']:.1f}%")

    # Pilot vs Non-Pilot High-Liquidity
    pilot_gdf = eval_sub_df[eval_sub_df["is_pilot"]]
    s_pilot = ic_stats(ic_per_date(pilot_gdf["p"], pilot_gdf["a"], pilot_gdf["d"]))
    subgroup_report["pilot_80_subset"] = s_pilot

    non_pilot_high_gdf = eval_sub_df[(eval_sub_df["vol_tercile"] == "high") & (~eval_sub_df["is_pilot"])]
    s_nph = ic_stats(ic_per_date(non_pilot_high_gdf["p"], non_pilot_high_gdf["a"], non_pilot_high_gdf["d"]))
    subgroup_report["non_pilot_high_liquidity"] = s_nph

    print(f"  Pilot 80 subset: IC={s_pilot['ic_mean']:+.4f}  IR={s_pilot['ic_ir']:+.4f}  t={s_pilot['t_stat']:+.3f}")
    print(f"  Non-Pilot High:  IC={s_nph['ic_mean']:+.4f}  IR={s_nph['ic_ir']:+.4f}  t={s_nph['t_stat']:+.3f}")

    # Sector-neutral IC
    df_sn = eval_sub_df.copy()
    df_sn["p_sn"] = df_sn.groupby(["d", "sector"])["p"].transform(lambda x: x - x.mean() if len(x) >= 2 else x * 0)
    df_sn["a_sn"] = df_sn.groupby(["d", "sector"])["a"].transform(lambda x: x - x.mean() if len(x) >= 2 else x * 0)
    s_sn = ic_stats(ic_per_date(df_sn["p_sn"], df_sn["a_sn"], df_sn["d"]))
    subgroup_report["sector_neutral"] = s_sn
    print(f"  Sector-Neutral:  IC={s_sn['ic_mean']:+.4f}  IR={s_sn['ic_ir']:+.4f}  t={s_sn['t_stat']:+.3f}")

    # Regime IC (h10)
    regime_report = {}
    for r_val, r_gdf in eval_sub_df.groupby("regime"):
        s_r = ic_stats(ic_per_date(r_gdf["p"], r_gdf["a"], r_gdf["d"]))
        regime_report[str(r_val)] = s_r
        if s_r["ic_mean"] is not None:
            print(f"  Regime {r_val:18s}: IC={s_r['ic_mean']:+.4f}  t={s_r['t_stat']:+.3f}  n={s_r['n_dates']}")

    # 5. Secondary Forecast Metrics
    print("\n" + "=" * 90)
    print("  SECONDARY FORECAST METRICS & QUALITIES")
    print("=" * 90)

    # MAE, RMSE vs Naive Return (Naive = 0 return)
    sec_metrics = []
    for h in HEADLINE:
        s_idx = h - 1
        p_h = pred_cum_return[:, s_idx]
        a_h = actual_cum_return[:, s_idx]
        naive_h = np.zeros_like(a_h)

        mae_tft = float(np.mean(np.abs(p_h - a_h)))
        mae_naive = float(np.mean(np.abs(naive_h - a_h)))
        rmse_tft = float(np.sqrt(np.mean((p_h - a_h) ** 2)))
        rmse_naive = float(np.sqrt(np.mean((naive_h - a_h) ** 2)))

        dir_acc = float(np.mean((p_h > 0) == (a_h > 0)))

        sec_metrics.append({
            "horizon": h,
            "tft_mae": mae_tft, "naive_mae": mae_naive,
            "mae_impr_pct": (1 - mae_tft / (mae_naive + 1e-12)) * 100,
            "tft_rmse": rmse_tft, "naive_rmse": rmse_naive,
            "rmse_impr_pct": (1 - rmse_tft / (rmse_naive + 1e-12)) * 100,
            "directional_accuracy": dir_acc
        })

    for row in sec_metrics:
        print(f"  h{row['horizon']:2d}: MAE={row['tft_mae']:.4f} (Naive={row['naive_mae']:.4f}, Impr={row['mae_impr_pct']:+.2f}%)  "
              f"RMSE={row['tft_rmse']:.4f} (Impr={row['rmse_impr_pct']:+.2f}%)  DirAcc={row['directional_accuracy']*100:.2f}%")

    # Quantile Crossings (for step predictions)
    crossings = quantile_crossing_metrics(pred, quantiles)
    print(f"\n  Quantile crossing rate (pre-sort): {crossings['crossing_rate']:.4%}")

    # 6. Direct Benchmark Comparison: 80 Pilot vs 250 Price vs 250 Return
    print("\n" + "=" * 90)
    print("  DIRECT BENCHMARK COMPARISON (h10 Horizon)")
    print("=" * 90)

    p250_data = json.loads(PRICE_250_JSON.read_text()) if PRICE_250_JSON.exists() else {}
    p250_h10 = p250_data.get("section_a_ranking", {}).get("h10", {})
    p250_d10 = p250_h10.get("deciles", {})

    r250_h10 = ranking_report["h10"]["raw"]
    r250_d10 = r250_h10.get("deciles", {})

    comp_table = {
        "h10_ic": {
            "pilot_80": 0.0901,
            "price_250": p250_h10.get("ic_mean"),
            "return_250": r250_h10.get("ic_mean"),
        },
        "h10_ic_ir": {
            "pilot_80": 0.4140,
            "price_250": p250_h10.get("ic_ir"),
            "return_250": r250_h10.get("ic_ir"),
        },
        "h10_t_stat": {
            "pilot_80": 4.430,
            "price_250": p250_h10.get("t_stat"),
            "return_250": r250_h10.get("t_stat"),
        },
        "h10_ic_pos_pct": {
            "pilot_80": 69.0,
            "price_250": p250_h10.get("pct_positive"),
            "return_250": r250_h10.get("pct_positive"),
        },
        "h10_ls_spread_pct": {
            "pilot_80": 8.996,
            "price_250": p250_d10.get("ls_spread_pct"),
            "return_250": r250_d10.get("ls_spread_pct"),
        },
        "h10_ls_pos_pct": {
            "pilot_80": 78.1,
            "price_250": p250_d10.get("ls_pos_pct"),
            "return_250": r250_d10.get("ls_pos_pct"),
        }
    }

    print(f"  {'Metric (h10)':<20} | {'80 Pilot':<12} | {'250 Price':<12} | {'250 Return':<12}")
    print("  " + "-" * 62)
    for m_key, vals in comp_table.items():
        v80 = f"{vals['pilot_80']:+.4f}" if isinstance(vals['pilot_80'], float) else str(vals['pilot_80'])
        vp  = f"{vals['price_250']:+.4f}" if isinstance(vals['price_250'], float) else str(vals['price_250'])
        vr  = f"{vals['return_250']:+.4f}" if isinstance(vals['return_250'], float) else str(vals['return_250'])
        print(f"  {m_key:<20} | {v80:<12} | {vp:<12} | {vr:<12}")

    # 7. Hypothesis Testing & Verdict Assembly
    epoch_0_pathology_resolved = bool(training_summary["best_epoch_number"] > 0)
    full_universe_improved = bool(r250_h10.get("ic_mean", 0) > p250_h10.get("ic_mean", 0))

    if full_universe_improved and r250_h10.get("ic_mean", 0) > 0.04:
        decision_class = "A — RETURN TARGET CLEARLY BETTER"
    elif full_universe_improved:
        decision_class = "B — RETURN TARGET PROMISING BUT INCONCLUSIVE"
    elif abs(r250_h10.get("ic_mean", 0) - p250_h10.get("ic_mean", 0)) < 0.01:
        decision_class = "C — RETURN TARGET NO BETTER"
    else:
        decision_class = "D — RETURN TARGET WORSE"

    eval_full_report = {
        "experiment_config": {
            "seed": SEED,
            "target": "close_return",
            "normalizer": "GroupNormalizer(scale_by_group=False, center=True, transformation=None)",
            "checkpoint": str(CKPT_PATH),
        },
        "training_summary": training_summary,
        "ranking_by_horizon": ranking_report,
        "subgroups_h10": subgroup_report,
        "regimes_h10": regime_report,
        "secondary_metrics": sec_metrics,
        "benchmark_comparison": comp_table,
        "hypothesis_verdict": {
            "epoch_0_pathology_resolved": epoch_0_pathology_resolved,
            "full_universe_improved": full_universe_improved,
            "decision_classification": decision_class,
            "recommend_518": bool(decision_class.startswith("A") or decision_class.startswith("B")),
        }
    }

    EVAL_JSON.write_text(json.dumps(eval_full_report, indent=2, default=str), encoding="utf-8")
    print(f"\n[eval] FULL EVALUATION COMPLETE — REPORT SAVED TO {EVAL_JSON}")
    print(f"[eval] CLASSIFICATION VERDICT: {decision_class}")
    print("=" * 90)

if __name__ == "__main__":
    main()
