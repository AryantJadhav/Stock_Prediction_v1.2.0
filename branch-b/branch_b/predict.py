#!/usr/bin/env python3
"""Branch B Production Inference Engine.

Usage:
    python -m branch_b.predict \
        --model /app/artifacts/model_518_relative.ckpt \
        --data /app/data/latest_corpus.parquet \
        --output /app/production/predictions/branch_b_predictions.parquet

Does NOT retrain the model. Loads frozen checkpoint, validates dataset schema,
computes multi-horizon & multi-quantile relative return forecasts, calculates
date-and-horizon-isolated cross-sectional ranks/percentiles, verifies quantile
monotonicity, and writes production Parquet + metadata JSON + validation JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

from branch_b.config import DailyConfig
from branch_b.daily import (
    DAILY_TARGET, filter_sufficient_history, prepare_daily_frame
)

MODEL_VERSION = "518-relative-v1"
FEATURE_VERSION = "v1.2.0"
# Horizons in BARS, read from the environment so one code path serves every
# timeframe. The project rule is 3x the bar period: a 15m model answers "what
# happens in the next 45 minutes" (3 bars), because a forecast reaching only one
# bar ahead has expired before ticks are ingested, features computed, the model
# run and an order placed.
#
# Default stays [1, 2, 5, 10] so the existing daily checkpoint and its stored
# predictions keep their meaning.
REQUIRED_HORIZONS = [int(h) for h in
                     os.environ.get("BRANCH_B_HORIZONS", "1,2,5,10").split(",")]


def sha256_file(path: Path) -> str:
    """Compute SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def validate_input_data(frame: pd.DataFrame, config: DailyConfig) -> dict:
    """Validate dataset schema, completeness, prices, and history before inference."""
    issues = []
    warnings = []

    req_cols = ["company_id", "date", "open", "high", "low", "close", "volume"]
    missing_cols = [c for c in req_cols if c not in frame.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    if "close" in frame.columns:
        invalid_prices = (frame["close"] <= 0).sum()
        if invalid_prices > 0:
            issues.append(f"Found {invalid_prices} rows with close <= 0")

    if "high" in frame.columns and "low" in frame.columns:
        invalid_hl = (frame["high"] < frame["low"]).sum()
        if invalid_hl > 0:
            issues.append(f"Found {invalid_hl} rows where high < low")

    if "company_id" in frame.columns and "date" in frame.columns:
        dups = frame.duplicated(subset=["company_id", "date"]).sum()
        if dups > 0:
            issues.append(f"Found {dups} duplicate (company_id, date) rows")

        company_counts = frame.groupby("company_id")["date"].count()
        short_history = company_counts[company_counts < config.required_history]
        if len(short_history) > 0:
            warnings.append(f"{len(short_history)} companies have < {config.required_history} days of history and will be excluded")

    status = "FAILED" if issues else "PASSED"
    return {
        "status": status,
        "validation_timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_rows": len(frame),
        "total_input_companies": int(frame["company_id"].nunique()) if "company_id" in frame.columns else 0,
        "date_range": [str(frame["date"].min()), str(frame["date"].max())] if "date" in frame.columns else [],
        "issues": issues,
        "warnings": warnings,
    }


def validate_quantiles(pred_matrix: np.ndarray, quantiles: list[float]) -> dict:
    """Validate quantile monotonicity: q10 <= q25 <= q50 <= q75 <= q90."""
    # pred_matrix shape: (N, H, Q)
    N, H, Q = pred_matrix.shape
    nan_count = int(np.isnan(pred_matrix).sum())
    inf_count = int(np.isinf(pred_matrix).sum())

    crossings = 0
    total_checks = N * H * (Q - 1)

    for q_idx in range(Q - 1):
        diff = pred_matrix[:, :, q_idx + 1] - pred_matrix[:, :, q_idx]
        crossings += int((diff < -1e-8).sum())

    crossing_pct = (crossings / total_checks * 100.0) if total_checks > 0 else 0.0

    return {
        "total_prediction_points": N * H,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "quantile_crossing_count": crossings,
        "quantile_crossing_pct": crossing_pct,
        "quantiles_evaluated": quantiles,
        "is_valid": bool(nan_count == 0 and inf_count == 0 and crossing_pct < 1.0),
    }


def run_production_inference(
    model_path: Path,
    data_path: Path,
    output_path: Path,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    start_date: str | None = None,
) -> dict:
    """Execute end-to-end production inference pipeline."""
    t0 = time.time()
    print("=" * 90)
    print(f"  BRANCH B — PRODUCTION INFERENCE ENGINE ({MODEL_VERSION})")
    print(f"  Model Path: {model_path}")
    print(f"  Data Path:  {data_path}")
    print(f"  Output Path:{output_path}")
    print(f"  Device:     {device}")
    print("=" * 90, flush=True)

    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    val_json_path = output_dir / "branch_b_data_validation.json"
    meta_json_path = output_dir / "branch_b_metadata.json"

    # 1. Compute File Checksums
    model_checksum = sha256_file(model_path)
    dataset_checksum = sha256_file(data_path)
    print(f"[checksum] Model SHA256:   {model_checksum}")
    print(f"[checksum] Dataset SHA256: {dataset_checksum}")

    # 2. Load Raw Dataset & Run Validation
    raw_frame = pd.read_parquet(data_path)
    config = DailyConfig(parquet_path=data_path)

    data_val_report = validate_input_data(raw_frame, config)
    val_json_path.write_text(json.dumps(data_val_report, indent=2), encoding="utf-8")
    print(f"[validation] Data validation status: {data_val_report['status']} (Saved to {val_json_path})")

    if data_val_report["status"] == "FAILED":
        print(f"CRITICAL ERROR: Data validation failed. Issues: {data_val_report['issues']}")
        sys.exit(1)

    # 3. Prepare Feature Frame (100% Causal)
    print("[prepare] Preparing daily feature frame and filtering history ...", flush=True)
    prepared = filter_sufficient_history(prepare_daily_frame(raw_frame, config), config)
    eligible_companies = sorted(prepared["company_id"].unique().tolist())
    excluded_companies = sorted(set(raw_frame["company_id"].unique()) - set(eligible_companies))

    # Why each stock was excluded. A stock is unservable when it has fewer daily
    # bars than encoder + horizon, so no window can be formed at all -- that is a
    # structural fact about the data, not a quality judgement, and downstream
    # consumers are told so explicitly rather than finding the stock missing.
    required_bars = config.max_encoder_length + config.max_prediction_length
    bars_available = raw_frame.groupby("company_id")["date"].nunique().to_dict()
    exclusion_reasons = {
        company: (f"INSUFFICIENT_HISTORY: {int(bars_available.get(company, 0))} daily bars "
                  f"available, {required_bars} required "
                  f"(encoder {config.max_encoder_length} + horizon {config.max_prediction_length})")
        for company in excluded_companies
    }

    print(f"[prepare] Eligible stocks: {len(eligible_companies)} | Excluded stocks: {len(excluded_companies)}")
    for company in excluded_companies:
        print(f"[prepare]   {company}: {exclusion_reasons[company]}")

    # Calculate relative return target derivative for history continuity
    prepared["sector_relative_return"] = prepared["close_return"] - prepared["sector_return"]

    # 4. Load Frozen TFT Model Checkpoint
    print(f"[model] Loading frozen model checkpoint from {model_path} ...", flush=True)
    model = TemporalFusionTransformer.load_from_checkpoint(str(model_path), map_location=device).eval()

    ds_params = model.dataset_parameters
    quantiles = list(model.loss.quantiles)
    print(f"[model] Loaded TFT model. Target: {ds_params.get('target')} | Quantiles: {quantiles}")

    # Companies the GroupNormalizer never saw have no centre or scale, so the
    # model cannot express a value for them. This is NOT the same as having too
    # little history: a stock that listed after the chronological train/val
    # boundary has thousands of bars, all of them in validation or test. On the
    # 15m corpus that was 50 of 529 companies (train ends 2024-06-07), and they
    # came back as forecasts of exactly Rs.0 -- a number that looks like data.
    # They are excluded and reported instead.
    _norm = getattr(ds_params.get("target_normalizer"), "norm_", None)
    unnormalised: set[str] = set()
    if isinstance(_norm, dict) and "company_id" in _norm:
        _codes = set(_norm["company_id"].index)
        _classes = dict(ds_params["categorical_encoders"]["company_id"].classes_)
        present = set(prepared["company_id"].astype(str).unique())
        unnormalised = {c for c in present
                        if _classes.get(c) is None or _classes[c] not in _codes}
    if unnormalised:
        before = len(prepared)
        prepared = prepared[~prepared["company_id"].astype(str).isin(unnormalised)].copy()
        print(f"[model] EXCLUDED {len(unnormalised)} companies with no normalizer "
              f"entry (absent from the training split): {before:,} -> "
              f"{len(prepared):,} rows. e.g. {sorted(unnormalised)[:6]}", flush=True)
        # Carried into the same reporting path as INSUFFICIENT_HISTORY, so the
        # assembler sees an explicit "no forecast" row rather than silence.
        for company in unnormalised:
            exclusion_reasons[company] = (
                "NO_TRAINING_HISTORY: company is absent from the model's training "
                "split (listed after the chronological train/validation boundary), "
                "so the target normalizer has no scale for it")
        excluded_companies = sorted(set(excluded_companies) | unnormalised)
        if prepared.empty:
            raise ValueError(
                "Every company in this corpus is absent from the model's training "
                "split; there is nothing this checkpoint can forecast.")

    # 5. Construct TimeSeriesDataSet
    if start_date is not None:
        lookback = config.max_encoder_length + config.max_prediction_length
        day_index = prepared.drop_duplicates("time_idx").set_index("date")["time_idx"].sort_index()
        on_or_after = day_index[day_index.index >= pd.Timestamp(start_date)]
        if len(on_or_after):
            cutoff = int(on_or_after.iloc[0]) - lookback
            before = len(prepared)
            prepared = prepared[prepared["time_idx"] >= cutoff].copy()
            gc.collect()
            print(f"[dataset] Windowed to predictions >= {start_date}: "
                  f"{before:,} -> {len(prepared):,} rows "
                  f"(kept {lookback} prior bars for encoder history)", flush=True)
    print("[dataset] Constructing TimeSeriesDataSet from checkpoint dataset parameters ...", flush=True)
    infer_ds = TimeSeriesDataSet.from_parameters(
        ds_params,
        prepared,
        stop_randomization=True,
        predict=False,
    )
    infer_loader = infer_ds.to_dataloader(train=False, batch_size=256, num_workers=0)

    print(f"[dataset] Generated {len(infer_ds):,} inference window samples.")

    # 6. Run Model Inference
    print("[predict] Executing neural network forward pass ...", flush=True)
    with torch.no_grad():
        res = model.predict(infer_loader, mode="quantiles", return_x=True)

    pred = (res.output if hasattr(res, "output") else res[0]).cpu().numpy().astype("float64")
    x = res.x if hasattr(res, "x") else res[1]

    N, H, Q = pred.shape
    print(f"[predict] Predictions output shape: ({N}, {H}, {Q})")

    # 7. Validate Quantile Monotonicity
    quantile_val_report = validate_quantiles(pred, quantiles)
    print(f"[validation] Quantile crossing rate: {quantile_val_report['quantile_crossing_pct']:.4f}% "
          f"(Crossings: {quantile_val_report['quantile_crossing_count']}, NaNs: {quantile_val_report['nan_count']})")

    # 8. Decode Metadata & Timestamps
    decoded_idx = infer_ds.decoded_index.copy()
    t2d = prepared.drop_duplicates("time_idx").set_index("time_idx")["date"].to_dict()

    if "time_idx_first_prediction" in decoded_idx.columns:
        decoded_idx["fc_tidx"] = decoded_idx["time_idx_first_prediction"].values - 1
    else:
        decoded_idx["fc_tidx"] = decoded_idx["time_idx"].values + config.max_encoder_length - 1

    decoded_idx["fc_date"] = decoded_idx["fc_tidx"].map(t2d)

    stock_sector = prepared.drop_duplicates("company_id").set_index("company_id")["sector"].fillna("Unknown").to_dict()
    stock_vol = prepared.groupby("company_id")["volume"].mean()
    vol_terciles = pd.qcut(stock_vol, 3, labels=["low", "mid", "high"]).astype(str).to_dict()

    if "market_regime" in prepared.columns:
        regime_lkp = (prepared.drop_duplicates(["company_id", "time_idx"])
                      .set_index(["company_id", "time_idx"])["market_regime"].to_dict())
    else:
        regime_lkp = {}

    # How the horizon axis is read depends on WHAT was forecast.
    #
    #   target "close"        -- each step is a PRICE LEVEL. Step h is read
    #                            directly. A np.cumsum lived here, which is
    #                            right for returns and wrong for levels: it
    #                            summed steps 1..h into roughly h times the real
    #                            price (a 45-min forecast came out at a median
    #                            of Rs.903 for a Rs.301 stock).
    #   target "close_return" -- each step is that BAR's return, so the return
    #                            over h bars is their running sum. Summing
    #                            simple returns approximates compounding; at
    #                            intraday magnitudes (~0.001 per bar) the error
    #                            is far below the model's own.
    # Read the target from the LOADED checkpoint, not the module default: a model
    # trained on returns must not be read as price levels (that turned every
    # forecast into ~ -100 %).
    target = ds_params.get("target", DAILY_TARGET)
    if target == "close_return":
        pred_ret = np.cumsum(pred, axis=1)          # cumulative return, (N,H,Q)
        pred_level = None                            # derived from the anchor below
    else:
        pred_level = pred                            # rupees, (N,H,Q)
        pred_ret = None

    # Anchor close: the last OBSERVED bar of each window, at fc_tidx. Forecast
    # prices are divided by it to produce the returns downstream consumers
    # (assembler, scoring, plots) actually want.
    close_lkp = (prepared.drop_duplicates(["company_id", "time_idx"])
                 .set_index(["company_id", "time_idx"])["close"])
    anchor_close = pd.MultiIndex.from_arrays(
        [decoded_idx["company_id"].values, decoded_idx["fc_tidx"].values]
    ).map(close_lkp).to_numpy(dtype="float64")
    missing_anchor = int(np.isnan(anchor_close).sum())
    if missing_anchor:
        print(f"[predict] WARNING: {missing_anchor:,} of {N:,} windows have no "
              "observed close at their anchor bar; their returns will be NaN.",
              flush=True)
    # Guard against a zero/absent anchor turning a finite price into an
    # infinite return -- NaN is honest, inf silently poisons every downstream
    # mean and rank.
    safe_anchor = np.where(
        np.isfinite(anchor_close) & (anchor_close > 0), anchor_close, np.nan)

    # 9. Format Production Output & Compute Isolated Ranks/Percentiles
    print("[format] Formatting multi-horizon output records & computing cross-sectional ranks ...", flush=True)
    records = []

    for h in REQUIRED_HORIZONS:
        h_idx = h - 1
        h_str = f"h{h}"

        # Price and return at this horizon, per quantile. Whichever the model
        # forecast directly is the authoritative one; the other is derived from
        # it through the anchor close.
        #
        # The `relative_return_*` names are kept because the assembler's schema
        # requires them, but they are SIMPLE returns -- nothing market-relative
        # is subtracted. Scoring must compare them to a plain forward return.
        if pred_ret is not None:
            r10_arr, r25_arr = pred_ret[:, h_idx, 0], pred_ret[:, h_idx, 1]
            r50_arr, r75_arr = pred_ret[:, h_idx, 2], pred_ret[:, h_idx, 3]
            r90_arr = pred_ret[:, h_idx, 4]
            c10_arr, c25_arr = safe_anchor * (1 + r10_arr), safe_anchor * (1 + r25_arr)
            c50_arr, c75_arr = safe_anchor * (1 + r50_arr), safe_anchor * (1 + r75_arr)
            c90_arr = safe_anchor * (1 + r90_arr)
        else:
            c10_arr, c25_arr = pred_level[:, h_idx, 0], pred_level[:, h_idx, 1]
            c50_arr, c75_arr = pred_level[:, h_idx, 2], pred_level[:, h_idx, 3]
            c90_arr = pred_level[:, h_idx, 4]
            r10_arr = c10_arr / safe_anchor - 1.0
            r25_arr = c25_arr / safe_anchor - 1.0
            r50_arr = c50_arr / safe_anchor - 1.0
            r75_arr = c75_arr / safe_anchor - 1.0
            r90_arr = c90_arr / safe_anchor - 1.0
        iqr_arr = r90_arr - r10_arr

        df_h = pd.DataFrame({
            "company_id": decoded_idx["company_id"].values,
            "prediction_timestamp": decoded_idx["fc_date"].values,
            "model_version": MODEL_VERSION,
            "horizon": h_str,
            "anchor_close": safe_anchor,
            "close_q10": c10_arr,
            "close_q25": c25_arr,
            "close_q50": c50_arr,
            "close_q75": c75_arr,
            "close_q90": c90_arr,
            "relative_return_q10": r10_arr,
            "relative_return_q25": r25_arr,
            "relative_return_q50": r50_arr,
            "relative_return_q75": r75_arr,
            "relative_return_q90": r90_arr,
            "uncertainty_iqr": iqr_arr,
            "fc_tidx": decoded_idx["fc_tidx"].values,
        })



        # SECTION 7 MANDATE: Calculate Cross-Sectional Rank & Percentile STRICTLY isolated per (date, horizon)
        # Nullable Int64, not int: a window whose anchor close is missing has a
        # NaN return and therefore no rank. Casting straight to int raised
        # IntCastingNaNError; ranking such a row anyway would invent an ordering
        # the model never expressed.
        df_h["cross_sectional_rank"] = (
            df_h.groupby("prediction_timestamp")["relative_return_q50"]
            .rank(ascending=False, method="first").astype("Int64"))
        grp_counts = df_h.groupby("prediction_timestamp")["relative_return_q50"].transform("count")
        df_h["cross_sectional_percentile"] = np.where(grp_counts > 1, (grp_counts - df_h["cross_sectional_rank"]) / (grp_counts - 1), 1.0)
        df_h["sector"] = df_h["company_id"].map(stock_sector)
        df_h["liquidity_tercile"] = df_h["company_id"].map(vol_terciles)
        df_h["market_regime"] = [regime_lkp.get((c, t), "unknown") for c, t in zip(df_h["company_id"], df_h["fc_tidx"])]

        # Provenance fields
        df_h["status"] = "OK"
        df_h["status_reason"] = None
        df_h["model_checksum"] = model_checksum
        df_h["dataset_checksum"] = dataset_checksum
        df_h["inference_timestamp"] = datetime.now(timezone.utc).isoformat()
        df_h["feature_version"] = FEATURE_VERSION

        if start_date is not None:
            df_h = df_h[df_h["prediction_timestamp"] >= pd.Timestamp(start_date)]
        df_h = df_h.drop(columns=["fc_tidx"])
        for _col in ("model_version", "horizon", "sector", "liquidity_tercile",
                     "market_regime", "model_checksum", "dataset_checksum",
                     "inference_timestamp", "feature_version", "status",
                     "status_reason", "company_id"):
            if _col in df_h.columns:
                df_h[_col] = df_h[_col].astype("category")
        records.append(df_h)

    production_df = pd.concat(records, ignore_index=True)
    records.clear()
    gc.collect()
    production_df["prediction_timestamp"] = pd.to_datetime(production_df["prediction_timestamp"])

    # Unservable stocks are reported, not omitted. Prediction fields stay NULL --
    # a sentinel number here would be indistinguishable from a real forecast --
    # and `status` carries the reason so the assembler can handle them
    # deliberately instead of silently seeing a shorter universe.
    if excluded_companies:
        as_of = production_df["prediction_timestamp"].max()
        unavailable = pd.DataFrame([
            {"company_id": company,
             "prediction_timestamp": as_of,
             "model_version": MODEL_VERSION,
             "horizon": f"h{h}",
             "anchor_close": np.nan,
             "close_q10": np.nan, "close_q25": np.nan, "close_q50": np.nan,
             "close_q75": np.nan, "close_q90": np.nan,
             "relative_return_q10": np.nan, "relative_return_q25": np.nan,
             "relative_return_q50": np.nan, "relative_return_q75": np.nan,
             "relative_return_q90": np.nan, "uncertainty_iqr": np.nan,
             "cross_sectional_rank": pd.NA, "cross_sectional_percentile": np.nan,
             "sector": stock_sector.get(company, "Unknown"),
             "liquidity_tercile": "unknown", "market_regime": "unknown",
             "status": "INSUFFICIENT_HISTORY",
             "status_reason": exclusion_reasons[company],
             "model_checksum": model_checksum, "dataset_checksum": dataset_checksum,
             "inference_timestamp": datetime.now(timezone.utc).isoformat(),
             "feature_version": FEATURE_VERSION}
            for company in excluded_companies for h in REQUIRED_HORIZONS])
        production_df = pd.concat([production_df, unavailable], ignore_index=True)
        print(f"[output] Added {len(unavailable):,} INSUFFICIENT_HISTORY rows "
              f"covering {len(excluded_companies)} unservable stocks")

    # Sort deterministically
    production_df = production_df.sort_values(
        by=["prediction_timestamp", "horizon", "cross_sectional_rank", "company_id"],
        na_position="last"
    ).reset_index(drop=True)

    # 10. Write Output Parquet
    production_df.to_parquet(output_path, index=False)
    print(f"[output] Saved {len(production_df):,} production prediction rows to {output_path}")

    # 11. Write Metadata JSON
    inference_duration = time.time() - t0
    metadata_report = {
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "model_path": str(model_path),
        "data_path": str(data_path),
        "output_path": str(output_path),
        "model_checksum": model_checksum,
        "dataset_checksum": dataset_checksum,
        "inference_timestamp": datetime.now(timezone.utc).isoformat(),
        "inference_duration_seconds": inference_duration,
        "device_used": device,
        "eligible_stocks_count": len(eligible_companies),
        "excluded_stocks_count": len(excluded_companies),
        "total_stocks_reported": int(production_df["company_id"].nunique()),
        "coverage": {
            "served": len(eligible_companies),
            "insufficient_history": len(excluded_companies),
            "reasons": exclusion_reasons,
        },
        "total_prediction_rows": len(production_df),
        "horizons": [f"h{h}" for h in REQUIRED_HORIZONS],
        "quantiles": quantiles,
        "data_validation": data_val_report,
        "quantile_validation": quantile_val_report,
    }
    meta_json_path.write_text(json.dumps(metadata_report, indent=2), encoding="utf-8")
    print(f"[metadata] Saved metadata report to {meta_json_path}")
    print("=" * 90)
    print("  PRODUCTION INFERENCE COMPLETED SUCCESSFULLY")
    print("=" * 90, flush=True)

    return metadata_report


def main():
    parser = argparse.ArgumentParser(description="Branch B Production Inference Engine")
    parser.add_argument("--model", type=Path, required=True, help="Path to frozen .ckpt model file")
    parser.add_argument("--data", type=Path, required=True, help="Path to daily corpus .parquet file")
    parser.add_argument("--output", type=Path, required=True, help="Path for output predictions .parquet file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    parser.add_argument("--start-date", type=str, default=None,
                        help="Only emit predictions on or after this date (YYYY-MM-DD). "
                             "Omit for the full history, which needs ~16GB+ RAM.")

    args = parser.parse_args()
    run_production_inference(args.model, args.data, args.output, args.device,
                             start_date=args.start_date)


if __name__ == "__main__":
    main()
