"""Phases 1-5: post-hoc calibration experiment on a frozen pilot checkpoint.

The checkpoint is never modified and the TFT is never retrained. Every calibrator
is fitted on the VALIDATION split and applied unchanged to test.

Read the sharpness numbers alongside the coverage numbers. Coverage bought with
unbounded width is not a result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer

from .calibrate import (IsotonicProbabilityCalibrator, auc_score, apply_conformal,
                        brier_score, conformal_offset, conformity_scores, coverage,
                        expected_calibration_error, probability_above)
from .config import DailyConfig, ModelConfig
from .daily import (build_daily_dataset, daily_categorical_manifest,
                    filter_sufficient_history, make_daily_encoders, prepare_daily_frame)
from .train_daily import purged_splits


def _predict(model, frame, config, encoders, batch_size):
    dataset = build_daily_dataset(frame, config, encoders)
    loader = dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    with torch.no_grad():
        result = model.predict(loader, mode="quantiles", return_x=True, return_index=True)
    to_np = lambda v: v.detach().cpu().numpy().astype("float64")
    return {
        # Sorted: this is the interval the system actually ships.
        "quantiles": np.sort(to_np(result.output), axis=-1),
        "actual": to_np(result.x["decoder_target"]),
        "anchor": to_np(result.x["encoder_target"])[:, -1],
        "company": result.index["company_id"].to_numpy(),
        "time_idx": result.index["time_idx"].to_numpy(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embargo-days", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.20, help="1-alpha target coverage")
    parser.add_argument("--label", default="original", help="name for this checkpoint in the report")
    args = parser.parse_args()

    config = DailyConfig(parquet_path=args.data)
    frame = pd.read_parquet(args.data)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)
    train, validation, test, split_report = purged_splits(prepared, config, args.embargo_days)
    encoders = make_daily_encoders(daily_categorical_manifest(prepared))

    model = TemporalFusionTransformer.load_from_checkpoint(
        args.checkpoint, map_location="cuda" if torch.cuda.is_available() else "cpu").eval()
    levels = np.asarray(list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles))
    i10, i50, i90 = (int(np.argmin(np.abs(levels - q))) for q in (0.1, 0.5, 0.9))

    print("[calib] predicting on VALIDATION (calibration set) ...", flush=True)
    val = _predict(model, validation, config, encoders, args.batch_size)
    print("[calib] predicting on TEST (untouched) ...", flush=True)
    tst = _predict(model, test, config, encoders, args.batch_size)
    steps = val["quantiles"].shape[1]
    print(f"[calib] validation windows={len(val['actual']):,} test windows={len(tst['actual']):,}")

    report = {"label": args.label, "alpha": args.alpha,
              "target_coverage": 1 - args.alpha,
              "validation_windows": int(len(val["actual"])),
              "test_windows": int(len(tst["actual"])),
              "test_range": split_report["date_ranges"]["test"],
              "validation_range": split_report["date_ranges"]["validation"],
              "phase1_conformal": [], "phase2_direction": [],
              "phase3_drift": [], "phase4_sharpness": [], "phase5_baselines": []}

    # ---------------------------------------------------------------- PHASE 1
    print("\n" + "=" * 104)
    print("PHASE 1 -- CONFORMAL QUANTILE CALIBRATION (offset fitted on validation only)")
    print("=" * 104)
    print(f"{'h':>3} {'n_val':>7} {'score p50':>10} {'score p80':>10} {'score p95':>10} "
          f"{'OFFSET':>10} {'cover_before':>13} {'cover_after':>12} {'calErr_after':>13}")
    offsets = {}
    for s in range(steps):
        v_lo, v_hi = val["quantiles"][:, s, i10], val["quantiles"][:, s, i90]
        scores = conformity_scores(v_lo, v_hi, val["actual"][:, s])
        offset = conformal_offset(v_lo, v_hi, val["actual"][:, s], args.alpha)
        offsets[s] = offset

        t_lo, t_hi = tst["quantiles"][:, s, i10], tst["quantiles"][:, s, i90]
        before = coverage(t_lo, t_hi, tst["actual"][:, s])
        c_lo, c_hi = apply_conformal(t_lo, t_hi, offset)
        after = coverage(c_lo, c_hi, tst["actual"][:, s])
        report["phase1_conformal"].append({
            "horizon": s + 1, "n_calibration": int(len(scores)),
            "score_p50": float(np.percentile(scores, 50)),
            "score_p80": float(np.percentile(scores, 80)),
            "score_p95": float(np.percentile(scores, 95)),
            "score_min": float(scores.min()), "score_max": float(scores.max()),
            "offset": offset,
            "coverage_before": before, "coverage_after": after,
            "calibration_error_before": abs(before - (1 - args.alpha)),
            "calibration_error_after": abs(after - (1 - args.alpha)),
        })
        print(f"{s+1:>3} {len(scores):>7} {np.percentile(scores,50):>10.3f} "
              f"{np.percentile(scores,80):>10.3f} {np.percentile(scores,95):>10.3f} "
              f"{offset:>10.3f} {before:>13.4f} {after:>12.4f} "
              f"{abs(after-(1-args.alpha)):>13.4f}")

    # per-stock coverage, before and after
    print("\n  per-stock coverage at h10 (target 0.80):")
    s = steps - 1
    t_lo, t_hi = tst["quantiles"][:, s, i10], tst["quantiles"][:, s, i90]
    c_lo, c_hi = apply_conformal(t_lo, t_hi, offsets[s])
    per_stock = pd.DataFrame({
        "company": tst["company"],
        "before": ((tst["actual"][:, s] >= t_lo) & (tst["actual"][:, s] <= t_hi)).astype(float),
        "after": ((tst["actual"][:, s] >= c_lo) & (tst["actual"][:, s] <= c_hi)).astype(float),
    }).groupby("company").mean()
    print(f"    before: min={per_stock['before'].min():.3f} median={per_stock['before'].median():.3f} "
          f"max={per_stock['before'].max():.3f}  >=0.75: {int((per_stock['before']>=0.75).sum())}/{len(per_stock)}")
    print(f"    after : min={per_stock['after'].min():.3f} median={per_stock['after'].median():.3f} "
          f"max={per_stock['after'].max():.3f}  >=0.75: {int((per_stock['after']>=0.75).sum())}/{len(per_stock)}")
    report["per_stock_coverage_h10"] = {
        "before": {"min": float(per_stock["before"].min()), "median": float(per_stock["before"].median()),
                   "max": float(per_stock["before"].max()),
                   "at_or_above_075": int((per_stock["before"] >= 0.75).sum())},
        "after": {"min": float(per_stock["after"].min()), "median": float(per_stock["after"].median()),
                  "max": float(per_stock["after"].max()),
                  "at_or_above_075": int((per_stock["after"] >= 0.75).sum())},
        "stocks": len(per_stock),
    }

    # ---------------------------------------------------------------- PHASE 2
    print("\n" + "=" * 104)
    print("PHASE 2 -- DIRECTION PROBABILITY CALIBRATION (isotonic, fitted on validation only)")
    print("=" * 104)
    print(f"{'h':>3} {'AUC_before':>11} {'AUC_after':>10} {'dAUC':>8} {'acc_before':>11} "
          f"{'acc_after':>10} {'brier_bef':>10} {'brier_aft':>10} {'ECE_bef':>8} {'ECE_aft':>8} "
          f"{'meanP_bef':>10} {'meanP_aft':>10} {'baseUp':>7}")
    calibrators = {}
    for s in range(steps):
        v_p = probability_above(val["quantiles"][:, s, :], levels, val["anchor"])
        v_y = (val["actual"][:, s] > val["anchor"]).astype(int)
        calibrator = IsotonicProbabilityCalibrator().fit(v_p, v_y)
        calibrators[s] = calibrator

        t_p = probability_above(tst["quantiles"][:, s, :], levels, tst["anchor"])
        t_y = (tst["actual"][:, s] > tst["anchor"]).astype(int)
        t_c = calibrator.transform(t_p)

        auc_before, auc_after = auc_score(t_p, t_y), auc_score(t_c, t_y)
        row = {
            "horizon": s + 1,
            "auc_before": auc_before, "auc_after": auc_after,
            "auc_delta": auc_after - auc_before,
            "accuracy_before": float(np.mean((t_p > 0.5).astype(int) == t_y)),
            "accuracy_after": float(np.mean((t_c > 0.5).astype(int) == t_y)),
            "brier_before": brier_score(t_p, t_y), "brier_after": brier_score(t_c, t_y),
            "ece_before": expected_calibration_error(t_p, t_y),
            "ece_after": expected_calibration_error(t_c, t_y),
            "mean_p_before": float(t_p.mean()), "mean_p_after": float(t_c.mean()),
            "base_rate_up": float(t_y.mean()),
        }
        report["phase2_direction"].append(row)
        print(f"{s+1:>3} {auc_before:>11.4f} {auc_after:>10.4f} {row['auc_delta']:>+8.4f} "
              f"{row['accuracy_before']:>11.4f} {row['accuracy_after']:>10.4f} "
              f"{row['brier_before']:>10.4f} {row['brier_after']:>10.4f} "
              f"{row['ece_before']:>8.4f} {row['ece_after']:>8.4f} "
              f"{row['mean_p_before']:>10.4f} {row['mean_p_after']:>10.4f} {row['base_rate_up']:>7.4f}")

    print("\n  P(up) distribution at h10, before -> after calibration:")
    s = steps - 1
    t_p = probability_above(tst["quantiles"][:, s, :], levels, tst["anchor"])
    t_c = calibrators[s].transform(t_p)
    for name, values in (("before", t_p), ("after", t_c)):
        print(f"    {name:<7} " + "  ".join(
            f"p{q}={np.percentile(values, q):.3f}" for q in (5, 25, 50, 75, 95)))
    report["p_up_distribution_h10"] = {
        "before": {f"p{q}": float(np.percentile(t_p, q)) for q in (5, 25, 50, 75, 95)},
        "after": {f"p{q}": float(np.percentile(t_c, q)) for q in (5, 25, 50, 75, 95)},
    }

    # ---------------------------------------------------------------- PHASE 3
    print("\n" + "=" * 104)
    print("PHASE 3 -- DRIFT TEST (fit on validation FIRST half, evaluate on SECOND half)")
    print("=" * 104)
    midpoint = np.median(val["time_idx"])
    first, second = val["time_idx"] <= midpoint, val["time_idx"] > midpoint
    print(f"  validation split by time_idx <= {midpoint:.0f}: "
          f"first={int(first.sum()):,} second={int(second.sum()):,}")
    print(f"{'h':>3} {'off_full':>9} {'off_1st':>9} {'cov_2nd':>9} {'cov_test':>9} "
          f"{'calErr_2nd':>11} {'calErr_test':>12} {'auc_2nd':>8} {'auc_test':>9}")
    for s in range(steps):
        lo, hi, truth = val["quantiles"][:, s, i10], val["quantiles"][:, s, i90], val["actual"][:, s]
        offset_first = conformal_offset(lo[first], hi[first], truth[first], args.alpha)
        h_lo, h_hi = apply_conformal(lo[second], hi[second], offset_first)
        cover_second = coverage(h_lo, h_hi, truth[second])
        cover_test = report["phase1_conformal"][s]["coverage_after"]

        p_first = probability_above(val["quantiles"][first][:, s, :], levels, val["anchor"][first])
        y_first = (truth[first] > val["anchor"][first]).astype(int)
        p_second = probability_above(val["quantiles"][second][:, s, :], levels, val["anchor"][second])
        y_second = (truth[second] > val["anchor"][second]).astype(int)
        drift_calibrator = IsotonicProbabilityCalibrator().fit(p_first, y_first)
        auc_second = auc_score(drift_calibrator.transform(p_second), y_second)

        row = {"horizon": s + 1, "offset_full_validation": offsets[s],
               "offset_first_half": offset_first,
               "coverage_second_half": cover_second, "coverage_test": cover_test,
               "calibration_error_second_half": abs(cover_second - (1 - args.alpha)),
               "calibration_error_test": abs(cover_test - (1 - args.alpha)),
               "auc_second_half": auc_second,
               "auc_test": report["phase2_direction"][s]["auc_after"]}
        report["phase3_drift"].append(row)
        print(f"{s+1:>3} {offsets[s]:>9.3f} {offset_first:>9.3f} {cover_second:>9.4f} "
              f"{cover_test:>9.4f} {abs(cover_second-(1-args.alpha)):>11.4f} "
              f"{abs(cover_test-(1-args.alpha)):>12.4f} {auc_second:>8.4f} "
              f"{row['auc_test']:>9.4f}")

    # ---------------------------------------------------------------- PHASE 4
    print("\n" + "=" * 104)
    print("PHASE 4 -- SHARPNESS: what did the coverage cost in width?")
    print("=" * 104)
    print(f"{'h':>3} {'w_mean_bef':>11} {'w_mean_aft':>11} {'w_med_bef':>10} {'w_med_aft':>10} "
          f"{'width x':>8} {'cov_gain':>9} {'cov per 1x':>11}")
    for s in range(steps):
        t_lo, t_hi = tst["quantiles"][:, s, i10], tst["quantiles"][:, s, i90]
        c_lo, c_hi = apply_conformal(t_lo, t_hi, offsets[s])
        before_width, after_width = t_hi - t_lo, c_hi - c_lo
        ratio = float(after_width.mean() / max(before_width.mean(), 1e-9))
        gain = (report["phase1_conformal"][s]["coverage_after"]
                - report["phase1_conformal"][s]["coverage_before"])
        row = {"horizon": s + 1,
               "width_mean_before": float(before_width.mean()),
               "width_mean_after": float(after_width.mean()),
               "width_median_before": float(np.median(before_width)),
               "width_median_after": float(np.median(after_width)),
               "width_ratio": ratio, "width_increase_pct": (ratio - 1) * 100,
               "coverage_gain": gain,
               "coverage_gain_per_width_multiple": gain / max(ratio - 1, 1e-9),
               "width_pct_of_price_before": float(np.median(before_width / tst["anchor"])),
               "width_pct_of_price_after": float(np.median(after_width / tst["anchor"]))}
        report["phase4_sharpness"].append(row)
        print(f"{s+1:>3} {before_width.mean():>11.3f} {after_width.mean():>11.3f} "
              f"{np.median(before_width):>10.3f} {np.median(after_width):>10.3f} "
              f"{ratio:>8.3f} {gain:>+9.4f} {gain/max(ratio-1,1e-9):>11.4f}")

    # ---------------------------------------------------------------- PHASE 5
    print("\n" + "=" * 104)
    print("PHASE 5 -- BASELINES: naive persistence vs uncalibrated vs calibrated")
    print("=" * 104)
    print(f"{'h':>3} {'MAE':>9} {'naiveMAE':>9} {'RMSE':>9} {'naiveRMSE':>10} "
          f"{'cov_unc':>8} {'cov_cal':>8} {'auc_unc':>8} {'auc_cal':>8} "
          f"{'brier_unc':>10} {'brier_cal':>10} {'acc_unc':>8} {'acc_cal':>8}")
    for s in range(steps):
        median = tst["quantiles"][:, s, i50]
        truth = tst["actual"][:, s]
        naive = tst["anchor"]
        d = report["phase2_direction"][s]
        row = {"horizon": s + 1,
               # MAE/RMSE are identical across uncalibrated and calibrated by
               # construction: calibration never touches the median.
               "mae": float(np.mean(np.abs(median - truth))),
               "rmse": float(np.sqrt(np.mean((median - truth) ** 2))),
               "naive_mae": float(np.mean(np.abs(naive - truth))),
               "naive_rmse": float(np.sqrt(np.mean((naive - truth) ** 2))),
               "coverage_uncalibrated": report["phase1_conformal"][s]["coverage_before"],
               "coverage_calibrated": report["phase1_conformal"][s]["coverage_after"],
               "auc_uncalibrated": d["auc_before"], "auc_calibrated": d["auc_after"],
               "brier_uncalibrated": d["brier_before"], "brier_calibrated": d["brier_after"],
               "accuracy_uncalibrated": d["accuracy_before"],
               "accuracy_calibrated": d["accuracy_after"],
               "base_rate_up": d["base_rate_up"]}
        report["phase5_baselines"].append(row)
        print(f"{s+1:>3} {row['mae']:>9.3f} {row['naive_mae']:>9.3f} {row['rmse']:>9.3f} "
              f"{row['naive_rmse']:>10.3f} {row['coverage_uncalibrated']:>8.4f} "
              f"{row['coverage_calibrated']:>8.4f} {row['auc_uncalibrated']:>8.4f} "
              f"{row['auc_calibrated']:>8.4f} {row['brier_uncalibrated']:>10.4f} "
              f"{row['brier_calibrated']:>10.4f} {row['accuracy_uncalibrated']:>8.4f} "
              f"{row['accuracy_calibrated']:>8.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {args.output}")


if __name__ == "__main__":
    main()
