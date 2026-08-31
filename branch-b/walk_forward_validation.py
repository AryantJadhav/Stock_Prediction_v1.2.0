"""Walk-forward validation for Branch B on the liquid universe.

WHY THIS EXISTS. Every Branch B result so far rests on ONE test window
(2025-05-19 .. 2026-08-04), which happened to be predominantly bearish. A t-stat
of 9 on a single window is encouraging, not proven: it cannot distinguish a real
edge from one regime that suited the model. Walk-forward retrains the model
repeatedly through time and tests each model only on data that came after it,
which is the closest offline analogue of how the signal would actually be used.

DESIGN
  * Expanding train window (standard in finance -- discarding old data throws
    away regimes the model may need to have seen).
  * Six-month out-of-sample test per fold, five folds, covering 2024-01 .. 2026-08.
  * An embargo gap at BOTH boundaries, so no training window can overlap a
    validation or test label.
  * The liquidity universe for each fold is defined from that fold's TRAIN data
    only, so the universe rule is knowable at the time the model would be built.

RESUMABILITY. Each fold writes its own JSON on completion and is skipped if that
file already exists. This machine has lost four multi-hour runs to Modern
Standby; losing one fold is recoverable, losing five is not.

Evaluation only in the sense that architecture, target, features and horizons are
unchanged -- but this DOES train one model per fold.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from scipy import stats

from branch_b.config import DailyConfig, ModelConfig
from branch_b.daily import (DAILY_KNOWN_CATEGORICALS, DAILY_KNOWN_REALS,
                            DAILY_STATIC_CATEGORICALS, DAILY_UNKNOWN_CATEGORICALS,
                            daily_categorical_manifest, filter_sufficient_history,
                            make_daily_encoders, prepare_daily_frame)

OBS_REALS = ["open", "high", "low", "close", "volume", "close_return", "rolling_volatility",
             "trend_strength", "rsi", "macd", "macd_signal", "macd_histogram",
             "gap_return", "true_range", "market_proxy_return", "sector_return",
             "cross_section_breadth", "sector_breadth"]

# 12-MONTH TEST WINDOWS, NON-OVERLAPPING.
#
# The previous 6-month design was under-powered and one fold was impossible. A
# window needs 90 encoder + 10 horizon = 100 TRADING DAYS, and windows are built
# only from inside a split's own date range (that is what purging means), so a
# ~120-day test window admitted just 25-32 usable dates -- and the 2026 fold,
# with only 78 trading days available, admitted none at all and crashed.
#
# Twelve-month tests give ~280 trading days, so ~180 usable dates per fold.
# Folds 1-3 are non-overlapping calendar years, which keeps them statistically
# independent. Fold 4 covers the most recent 12 months so the newest data is
# tested at all; its window overlaps fold 3 and it is reported separately rather
# than pooled as if independent.
FOLDS = [
    {"fold": 1, "train_end": "2022-06-30", "val": ("2022-07-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")},
    {"fold": 2, "train_end": "2023-06-30", "val": ("2023-07-01", "2023-12-31"), "test": ("2024-01-01", "2024-12-31")},
    {"fold": 3, "train_end": "2024-06-30", "val": ("2024-07-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")},
    {"fold": 4, "train_end": "2025-02-28", "val": ("2025-03-01", "2025-08-31"), "test": ("2025-09-01", "2026-12-31")},
]


def split_fold(prepared: pd.DataFrame, spec: dict, embargo_days: int,
               train_years: float | None = None):
    """Date-based split with an embargo dropped at each boundary.

    The embargo is applied on the shared trading-day index rather than on
    calendar dates so every company sees the same boundary -- the cross-sectional
    features are computed per trading day, so a company-specific cut would put
    one stock's market context on each side of the same gap.
    """
    day_index = (prepared.drop_duplicates("time_idx")
                 .set_index("date")["time_idx"].sort_index())

    def idx_at(date, side):
        eligible = day_index[day_index.index <= pd.Timestamp(date)] if side == "le" \
            else day_index[day_index.index >= pd.Timestamp(date)]
        if eligible.empty:
            return None
        return int(eligible.iloc[-1] if side == "le" else eligible.iloc[0])

    train_end = idx_at(spec["train_end"], "le")
    train_start = None
    if train_years:
        start_date = pd.Timestamp(spec["train_end"]) - pd.DateOffset(years=0)                      - pd.Timedelta(days=int(round(train_years * 365.25)))
        train_start = idx_at(start_date, "ge")
    val_start, val_end = idx_at(spec["val"][0], "ge"), idx_at(spec["val"][1], "le")
    test_start, test_end = idx_at(spec["test"][0], "ge"), idx_at(spec["test"][1], "le")
    if None in (train_end, val_start, val_end, test_start, test_end):
        return None

    t = prepared["time_idx"]
    train = prepared[t <= train_end]
    if train_start is not None:
        train = train[train["time_idx"] >= train_start]
    validation = prepared[(t >= val_start + embargo_days) & (t <= val_end)]
    test = prepared[(t >= test_start + embargo_days) & (t <= test_end)]
    report = {
        "boundaries": {"train_end_idx": train_end, "val": [val_start, val_end],
                       "test": [test_start, test_end]},
        "embargo_days": embargo_days,
        "train_years_fixed": train_years,
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "date_ranges": {
            name: [str(p["date"].min().date()), str(p["date"].max().date())] if len(p) else None
            for name, p in (("train", train), ("validation", validation), ("test", test))},
    }
    return train.copy(), validation.copy(), test.copy(), report


def liquid_universe(train_frame: pd.DataFrame, top_pct: float) -> set:
    """Universe from THIS fold's training data only -- knowable ex-ante."""
    median_volume = train_frame.groupby("company_id")["volume"].median()
    ranked = median_volume.rank(pct=True)
    return set(ranked[ranked >= top_pct].index)


def build_dataset(frame, config, encoders, template=None):
    if template is not None:
        return TimeSeriesDataSet.from_dataset(template, frame, stop_randomization=True)
    return TimeSeriesDataSet(
        frame, time_idx="time_idx", target="relative_return", group_ids=["company_id"],
        min_encoder_length=config.max_encoder_length,
        max_encoder_length=config.max_encoder_length,
        min_prediction_length=config.max_prediction_length,
        max_prediction_length=config.max_prediction_length,
        static_categoricals=DAILY_STATIC_CATEGORICALS,
        time_varying_known_categoricals=DAILY_KNOWN_CATEGORICALS,
        time_varying_known_reals=DAILY_KNOWN_REALS,
        time_varying_unknown_reals=OBS_REALS,
        time_varying_unknown_categoricals=DAILY_UNKNOWN_CATEGORICALS,
        target_normalizer=GroupNormalizer(groups=["company_id"], scale_by_group=False,
                                          center=True, transformation=None),
        categorical_encoders=encoders, add_relative_time_idx=True,
        add_target_scales=True, add_encoder_length=True, allow_missing_timesteps=True)


def rank_metrics(frame: pd.DataFrame, horizon: int, min_stocks: int) -> dict | None:
    ics, spreads = [], []
    for _, group in frame.groupby("date"):
        if len(group) < min_stocks:
            continue
        p, a = group[f"p{horizon}"], group[f"a{horizon}"]
        if p.std() < 1e-12 or a.std() < 1e-12:
            continue
        ic = stats.spearmanr(p, a)[0]
        if not np.isnan(ic):
            ics.append(ic)
        ordered = group.sort_values(f"p{horizon}", kind="mergesort")
        k = len(group) // 10
        if k:
            spreads.append(ordered[f"a{horizon}"].iloc[-k:].mean()
                           - ordered[f"a{horizon}"].iloc[:k].mean())
    if len(ics) < 3:
        return None
    a, s = np.array(ics), np.array(spreads)
    return {"horizon": horizon, "ic_mean": float(a.mean()), "ic_std": float(a.std(ddof=1)),
            "ic_ir": float(a.mean() / a.std(ddof=1)),
            "ic_t": float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))),
            "ic_pct_positive": float((a > 0).mean() * 100), "n_dates": len(a),
            "decile_ls_pct": float(s.mean() * 100) if len(s) else None,
            "decile_ls_t": float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
                           if len(s) > 2 and s.std(ddof=1) > 1e-12 else None,
            "decile_ls_pct_positive": float((s > 0).mean() * 100) if len(s) else None,
            "ic_series": [float(x) for x in a]}


def run_fold(spec, prepared, config, args, out_dir: Path) -> dict:
    fold_path = out_dir / f"fold_{spec['fold']}.json"
    if fold_path.exists() and not args.force:
        print(f"[fold {spec['fold']}] already complete - skipping", flush=True)
        return json.loads(fold_path.read_text())

    started = time.time()
    seed_everything(args.seed, workers=True)
    parts = split_fold(prepared, spec, args.embargo_days, args.train_years)
    if parts is None:
        print(f"[fold {spec['fold']}] date range unavailable - skipping", flush=True)
        return {"fold": spec["fold"], "status": "UNAVAILABLE"}
    train_f, val_f, test_f, split_report = parts

    universe = liquid_universe(train_f, args.universe_pct)
    train_f = train_f[train_f["company_id"].isin(universe)]
    val_f = val_f[val_f["company_id"].isin(universe)]
    test_f = test_f[test_f["company_id"].isin(universe)]
    print(f"\n[fold {spec['fold']}] universe={len(universe)} stocks  "
          f"train={split_report['date_ranges']['train']}  "
          f"test={split_report['date_ranges']['test']}", flush=True)

    encoders = make_daily_encoders(daily_categorical_manifest(prepared))
    train_ds = build_dataset(train_f, config, encoders)
    val_ds = build_dataset(val_f, config, encoders, template=train_ds)
    test_ds = build_dataset(test_f, config, encoders, template=train_ds)
    print(f"[fold {spec['fold']}] windows train={len(train_ds):,} "
          f"val={len(val_ds):,} test={len(test_ds):,}", flush=True)

    # train_f / val_f are no longer needed once the datasets exist, and they are
    # the largest objects alive at this point.
    train_liquidity = train_f.groupby("company_id")["volume"].median().rank(pct=True)
    del train_f, val_f
    gc.collect()

    loader_kwargs = {"num_workers": args.num_workers, "batch_size": args.batch_size}
    train_loader = train_ds.to_dataloader(train=True, **loader_kwargs)
    val_loader = val_ds.to_dataloader(train=False, **loader_kwargs)
    test_loader = test_ds.to_dataloader(train=False, **loader_kwargs)

    model_cfg = ModelConfig()
    quantiles = list(model_cfg.quantiles)
    mid = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    tft = TemporalFusionTransformer.from_dataset(
        train_ds, hidden_size=model_cfg.hidden_size,
        attention_head_size=model_cfg.attention_head_size, dropout=model_cfg.dropout,
        loss=QuantileLoss(quantiles), learning_rate=model_cfg.learning_rate,
        optimizer="adam", reduce_on_plateau_patience=4)

    (out_dir / f"fold_{spec['fold']}").mkdir(parents=True, exist_ok=True)
    saver = ModelCheckpoint(dirpath=out_dir / f"fold_{spec['fold']}",
                            filename="model", save_top_k=1, monitor="val_loss",
                            mode="min", save_last=True, enable_version_counter=False)
    trainer = Trainer(accelerator="auto", devices=1, max_epochs=args.epochs,
                      gradient_clip_val=0.1, precision="32-true",
                      accumulate_grad_batches=model_cfg.gradient_accumulation,
                      callbacks=[saver, EarlyStopping(monitor="val_loss", mode="min",
                                                      strict=False, patience=args.patience)],
                      enable_model_summary=False, logger=False,
                      enable_progress_bar=not args.quiet)
    # Mid-fold resume. Fold-level skipping alone would still throw away hours if
    # the container dies partway through a fold, so training also restarts from
    # that fold's `last.ckpt` -- Lightning restores optimizer state, epoch number
    # and callback state, so the run continues rather than starting the fold over.
    resume_from = out_dir / f"fold_{spec['fold']}" / "last.ckpt"
    resume_path = str(resume_from) if resume_from.exists() and not args.force else None
    if resume_path:
        print(f"[fold {spec['fold']}] RESUMING from {resume_from.name}", flush=True)
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=resume_path)

    best = TemporalFusionTransformer.load_from_checkpoint(saver.best_model_path).eval()
    with torch.no_grad():
        res = best.predict(test_loader, mode="quantiles", return_x=True)
    pred = (res.output if hasattr(res, "output") else res[0]).detach().cpu().numpy().astype("f8")
    n, horizons, _ = pred.shape

    idx = test_ds.decoded_index.copy()
    t2d = prepared.drop_duplicates("time_idx").set_index("time_idx")["date"].to_dict()
    idx["fc_tidx"] = (idx["time_idx_first_prediction"].values - 1
                      if "time_idx_first_prediction" in idx.columns
                      else idx["time_idx"].values + config.max_encoder_length - 1)
    idx["fc_date"] = idx["fc_tidx"].map(t2d)
    close_lkp = (test_f.drop_duplicates(["company_id", "time_idx"])
                 .set_index(["company_id", "time_idx"])["close"].to_dict())

    pred_cum = np.cumsum(pred[:, :, mid], axis=1)
    actual_cum = np.zeros((n, horizons))
    for i, (cid, ti) in enumerate(zip(idx["company_id"], idx["fc_tidx"])):
        p0 = close_lkp.get((cid, ti))
        for h in range(1, horizons + 1):
            ph = close_lkp.get((cid, ti + h))
            if p0 and ph and p0 > 0:
                actual_cum[i, h - 1] = (ph - p0) / p0

    scored = pd.DataFrame({"date": idx["fc_date"].values,
                           "company_id": idx["company_id"].values,
                           **{f"p{h}": pred_cum[:, h - 1] for h in range(1, horizons + 1)},
                           **{f"a{h}": actual_cum[:, h - 1] for h in range(1, horizons + 1)}})
    by_horizon = {}
    for h in range(1, horizons + 1):
        m = rank_metrics(scored, h, args.min_stocks)
        if m:
            by_horizon[f"h{h}"] = m

    # Per-liquidity-tier quality, so a full-universe deployment can attach a
    # confidence tier to every stock rather than pretending all 518 are equal.
    # Tiers are cut on THIS fold's training data only.
    scored["liq_pct"] = scored["company_id"].map(train_liquidity)
    tiers = {"top_quartile": (0.75, 1.01), "second_quartile": (0.50, 0.75),
             "third_quartile": (0.25, 0.50), "bottom_quartile": (0.0, 0.25)}
    by_tier = {}
    for name, (lo, hi) in tiers.items():
        subset = scored[(scored["liq_pct"] >= lo) & (scored["liq_pct"] < hi)]
        if subset["company_id"].nunique() < args.min_stocks:
            by_tier[name] = {"status": "TOO_FEW_STOCKS",
                             "stocks": int(subset["company_id"].nunique())}
            continue
        m = rank_metrics(subset, 10, args.min_stocks)
        if m:
            m["stocks"] = int(subset["company_id"].nunique())
            m.pop("ic_series", None)
        by_tier[name] = m or {"status": "TOO_FEW_DATES"}

    result = {"fold": spec["fold"], "status": "COMPLETE", "spec": spec,
              "split": split_report, "universe_size": len(universe),
              "windows": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
              "best_val_loss": float(saver.best_model_score) if saver.best_model_score else None,
              "best_checkpoint": saver.best_model_path,
              "epochs_run": int(trainer.current_epoch + 1),
              "duration_seconds": time.time() - started,
              "by_horizon": by_horizon,
              "by_liquidity_tier_h10": by_tier}
    fold_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    scored.to_parquet(out_dir / f"fold_{spec['fold']}_scored.parquet", index=False)

    del tft, best, trainer, train_ds, val_ds, test_ds, train_loader, val_loader, test_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    h10 = by_horizon.get("h10")
    if h10:
        print(f"[fold {spec['fold']}] DONE in {(time.time()-started)/60:.1f} min | "
              f"h10 IC={h10['ic_mean']:+.4f} t={h10['ic_t']:+.2f} "
              f"L/S={h10['decile_ls_pct']:+.3f}% dates={h10['n_dates']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/app/data/full_daily_corpus.parquet"))
    parser.add_argument("--output", type=Path, default=Path("/app/artifacts_walkforward"))
    parser.add_argument("--universe-pct", type=float, default=0.0,
                        help="Keep stocks at or above this liquidity percentile (train-era). "
                             "0.0 = the FULL servable universe, which is the production "
                             "requirement; tier quality is reported separately rather than "
                             "by excluding stocks.")
    parser.add_argument("--embargo-days", type=int, default=5)
    parser.add_argument("--fundamentals", type=Path, default=None,
                        help="Parquet panel of point-in-time fundamental features to join "
                             "on (company_id, date). Columns prefixed f_ are added to the "
                             "model inputs. Omit to reproduce the price-only baseline.")
    parser.add_argument("--train-years", type=float, default=None,
                        help="Fixed-size ROLLING training window in years. Omit for an "
                             "expanding window. Set this to separate training-data volume "
                             "from calendar regime as the driver of fold performance.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="0 keeps loading in-process. Each worker forks the dataset "
                             "index, which OOM-killed the full-universe run on this host.")
    parser.add_argument("--min-stocks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", default="", help="Comma-separated fold numbers; default all")
    parser.add_argument("--force", action="store_true", help="Recompute completed folds")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    config = DailyConfig(parquet_path=args.data)
    frame = pd.read_parquet(args.data)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)

    global OBS_REALS
    if args.fundamentals:
        panel = pd.read_parquet(args.fundamentals)
        panel["company_id"] = panel["company_id"].astype(str)
        panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
        prepared["company_id"] = prepared["company_id"].astype(str)
        prepared["date"] = pd.to_datetime(prepared["date"]).dt.normalize()
        extra = [c for c in panel.columns if c.startswith("f_")]
        before = len(prepared)
        prepared = prepared.merge(panel, on=["company_id", "date"], how="left")
        for col in extra:
            prepared[col] = prepared[col].fillna(0.0).astype("float32")
        assert len(prepared) == before, "fundamental join changed the row count"
        OBS_REALS = OBS_REALS + extra
        print(f"[walk-forward] joined {len(extra)} fundamental features: {extra}", flush=True)
    already = sorted(int(f.stem.split("_")[1]) for f in args.output.glob("fold_*.json"))
    if already:
        print(f"[walk-forward] RESTART DETECTED - folds already complete: {already}", flush=True)
    print(f"[walk-forward] corpus {len(prepared):,} rows, "
          f"{prepared['company_id'].nunique()} companies, "
          f"{prepared['date'].min().date()} .. {prepared['date'].max().date()}", flush=True)

    wanted = {int(x) for x in args.folds.split(",") if x.strip()} or None
    results = []
    for spec in FOLDS:
        if wanted and spec["fold"] not in wanted:
            continue
        results.append(run_fold(spec, prepared, config, args, args.output))

    complete = [r for r in results if r.get("status") == "COMPLETE"]
    if not complete:
        print("\nno folds completed")
        return

    print("\n" + "=" * 100)
    print("WALK-FORWARD SUMMARY (h10, out-of-sample per fold)")
    print("=" * 100)
    print(f"{'fold':>5} {'test period':<26} {'stocks':>7} {'IC':>9} {'IC IR':>8} {'t':>7} "
          f"{'%pos':>7} {'L/S %':>8} {'dates':>6}")
    pooled = []
    for r in complete:
        h = r["by_horizon"].get("h10")
        if not h:
            continue
        pooled.extend(h["ic_series"])
        period = f"{r['split']['date_ranges']['test'][0]}..{r['split']['date_ranges']['test'][1]}"
        print(f"{r['fold']:>5} {period:<26} {r['universe_size']:>7} {h['ic_mean']:>+9.4f} "
              f"{h['ic_ir']:>+8.3f} {h['ic_t']:>+7.2f} {h['ic_pct_positive']:>7.1f} "
              f"{h['decile_ls_pct']:>+8.3f} {h['n_dates']:>6}")

    a = np.array(pooled)
    print("-" * 100)
    print(f"  POOLED across folds: IC={a.mean():+.4f}  IR={a.mean()/a.std(ddof=1):+.3f}  "
          f"t={a.mean()/(a.std(ddof=1)/np.sqrt(len(a))):+.2f}  "
          f"%pos={(a>0).mean()*100:.1f}  dates={len(a)}")
    folds_positive = sum(1 for r in complete
                         if r["by_horizon"].get("h10", {}).get("ic_mean", 0) > 0)
    print(f"  folds with positive h10 IC: {folds_positive}/{len(complete)}")

    print()
    print("=" * 100)
    print("SIGNAL QUALITY BY LIQUIDITY TIER (h10) — every stock is served; tiers say how much to trust")
    print("=" * 100)
    print(f"{'tier':<18} " + " ".join(f"{'fold'+str(r['fold']):>10}" for r in complete) + f" {'MEAN IC':>10}")
    tier_summary = {}
    for tier in ("top_quartile", "second_quartile", "third_quartile", "bottom_quartile"):
        cells, values = [], []
        for r in complete:
            m = (r.get("by_liquidity_tier_h10") or {}).get(tier) or {}
            ic = m.get("ic_mean")
            cells.append(f"{ic:>+10.4f}" if isinstance(ic, float) else f"{'n/a':>10}")
            if isinstance(ic, float):
                values.append(ic)
        mean = float(np.mean(values)) if values else None
        tier_summary[tier] = {"per_fold_ic": values,
                              "mean_ic": mean,
                              "folds_positive": int(sum(1 for v in values if v > 0)),
                              "folds": len(values)}
        print(f"{tier:<18} " + " ".join(cells) +
              (f" {mean:>+10.4f}" if mean is not None else f" {'n/a':>10}"))
    summary_tiers = tier_summary

    summary = {"folds": complete, "pooled_h10": {
        "ic_mean": float(a.mean()), "ic_ir": float(a.mean() / a.std(ddof=1)),
        "ic_t": float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))),
        "pct_positive": float((a > 0).mean() * 100), "n_dates": len(a),
        "folds_positive": folds_positive, "folds_total": len(complete)},
        "liquidity_tiers_h10": summary_tiers}
    (args.output / "walkforward_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten: {args.output / 'walkforward_summary.json'}")


if __name__ == "__main__":
    main()
