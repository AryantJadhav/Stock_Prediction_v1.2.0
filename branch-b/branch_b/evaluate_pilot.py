"""Evaluate a daily pilot checkpoint on the held-out TEST split.

Everything is measured against a naive persistence baseline, because "the loss
went down" says nothing on its own: a model that learns to echo the last close
back will also show a falling loss. Beating persistence is the evidence.

Quantile behaviour is measured PRE-SORT so the export-time monotonicity repair
cannot disguise what the model actually emitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer

from .config import DailyConfig, ModelConfig
from .daily import (build_daily_dataset, daily_categorical_manifest,
                    filter_sufficient_history, make_daily_encoders, prepare_daily_frame)
from .evaluate import horizon_metrics, quantile_crossing_metrics
from .train_daily import purged_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embargo-days", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--neutral-band", type=float, default=0.002,
                        help="Band for the 3-class direction split, as a fraction of price")
    parser.add_argument("--horizons", default="1,2,5,10")
    args = parser.parse_args()

    config = DailyConfig(parquet_path=args.data)
    frame = pd.read_parquet(args.data)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)
    train, _, test, split_report = purged_splits(prepared, config, args.embargo_days)

    encoders = make_daily_encoders(daily_categorical_manifest(prepared))
    dataset = build_daily_dataset(test, config, encoders)
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=0)
    print(f"[pilot] test windows: {len(dataset):,}", flush=True)

    model = TemporalFusionTransformer.load_from_checkpoint(args.checkpoint, map_location="cpu").eval()
    quantiles = list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles)
    with torch.no_grad():
        # predict(return_x=True) returns a Prediction NAMEDTUPLE (output, x, index,
        # decoder_lengths, y) in pytorch-forecasting 1.x -- unpacking it into two
        # names raises "too many values to unpack". Read the fields by name, and
        # keep the 2-tuple path so an older release still works.
        result = model.predict(loader, mode="quantiles", return_x=True)
    prediction = result.output if hasattr(result, "output") else result[0]
    x = result.x if hasattr(result, "x") else result[1]

    to_numpy = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    pred = to_numpy(prediction).astype("float64")
    actual = to_numpy(x["decoder_target"]).astype("float64")
    # Persistence: carry the last observed close forward across the horizon.
    naive = np.repeat(to_numpy(x["encoder_target"])[:, -1, None], actual.shape[1], axis=1).astype("float64")

    crossings = quantile_crossing_metrics(pred, quantiles)
    strict = horizon_metrics(pred, actual, naive, quantiles, neutral_band=0.0)
    banded = horizon_metrics(pred, actual, naive, quantiles, neutral_band=args.neutral_band)

    wanted = [int(h) for h in args.horizons.split(",")]
    report = {
        "checkpoint": str(args.checkpoint),
        "test_windows": int(len(dataset)),
        "test_range": split_report["date_ranges"]["test"],
        "companies": int(test["company_id"].nunique()),
        "quantiles": quantiles,
        "quantile_diagnostics": crossings,
        "by_horizon": strict,
        "by_horizon_with_neutral_band": banded,
        "neutral_band": args.neutral_band,
        "headline_horizons": wanted,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    print("=" * 94)
    print(f"PILOT EVALUATION  --  {report['companies']} stocks, {len(dataset):,} test windows, "
          f"{report['test_range'][0]} .. {report['test_range'][1]}")
    print("=" * 94)
    header = (f"{'h':>3} {'MAE':>10} {'naiveMAE':>10} {'MAE impr':>9} "
              f"{'RMSE':>10} {'naiveRMSE':>10} {'RMSE impr':>9} "
              f"{'cover80':>8} {'calErr':>7} {'dirAcc':>7} {'beats':>6}")
    print(header)
    print("-" * len(header))
    for row in strict:
        if row["horizon"] not in wanted:
            continue
        print(f"{row['horizon']:>3} {row['mae']:>10.4f} {row['naive_mae']:>10.4f} "
              f"{100*row['mae_improvement_vs_naive']:>8.2f}% "
              f"{row['rmse']:>10.4f} {row['naive_rmse']:>10.4f} "
              f"{100*row['rmse_improvement_vs_naive']:>8.2f}% "
              f"{row['interval_80_coverage']:>8.4f} {row['interval_80_calibration_error']:>7.4f} "
              f"{row['directional_accuracy']:>7.4f} {str(row['beats_naive']):>6}")

    print()
    print("direction split (neutral band "
          f"{args.neutral_band:.3%} of price):")
    print(f"{'h':>3} {'bull n':>8} {'bull prec':>10} {'bear n':>8} {'bear prec':>10} "
          f"{'neut n':>8} {'neut prec':>10}")
    for row in banded:
        if row["horizon"] not in wanted:
            continue
        fmt = lambda v: f"{v:.4f}" if v is not None else "   n/a"
        print(f"{row['horizon']:>3} {row['bullish_predicted']:>8} {fmt(row['bullish_precision']):>10} "
              f"{row['bearish_predicted']:>8} {fmt(row['bearish_precision']):>10} "
              f"{row['neutral_predicted']:>8} {fmt(row['neutral_precision']):>10}")

    print()
    print("quantile behaviour (PRE-SORT):")
    print(f"  crossing rate                     : {crossings['crossing_rate']:.4%}")
    print(f"  forecasts with >=1 crossing       : {crossings['forecasts_with_any_crossing']:.4%}")
    print(f"  median crossing magnitude         : {crossings['median_crossing_magnitude_pct_of_median']:.3f}% of median")
    print(f"  sorting changes median forecast in: {crossings['median_forecast_change_rate']:.4%} of forecasts")
    print(f"  mean median shift from sorting    : {crossings['mean_median_forecast_shift']:.4f}")
    print("  by quantile pair: " + json.dumps(
        {k: round(v, 4) for k, v in crossings["crossing_rate_by_quantile_pair"].items()}))
    print("  by horizon      : " + ", ".join(
        f"t+{i+1}={v:.3f}" for i, v in enumerate(crossings["crossing_rate_by_horizon"])))

    beaten = sum(1 for row in strict if row["beats_naive"])
    print()
    print(f"SUMMARY: beats persistence at {beaten}/{len(strict)} horizons")
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
