"""Cross-sectional ranking analysis for the daily TFT checkpoint.

This answers the core question from the 80-stock pilot:

    Does Branch B's stock-ranking signal generalise to a larger universe?

Metrics computed:
    - Information Coefficient (IC) = rank correlation(predicted return, actual return)
    - IC IR = mean(IC) / std(IC) — signal-to-noise ratio of ranking
    - t-stat on IC
    - Decile portfolio spreads (top vs bottom)
    - Regime-conditional IC
    - Demeaning analysis (how much of the error is market-level bias)
    - Long/short spread consistency

Every metric is computed per cross-sectional DATE, then aggregated, because
ranking is meaningful only within a day — comparing a prediction for RELIANCE
today against TATA tomorrow is not stock selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer
from scipy.stats import spearmanr

from .config import DailyConfig, ModelConfig
from .daily import (build_daily_dataset, daily_categorical_manifest,
                    filter_sufficient_history, make_daily_encoders, prepare_daily_frame)
from .train_daily import purged_splits


def _to_numpy(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def cross_sectional_ic(pred_returns: pd.Series, actual_returns: pd.Series,
                       dates: pd.Series, min_stocks: int = 10) -> pd.DataFrame:
    """Compute per-date Spearman rank IC between predicted and actual returns."""
    df = pd.DataFrame({"pred": pred_returns, "actual": actual_returns, "date": dates})
    results = []
    for date, group in df.groupby("date"):
        if len(group) < min_stocks:
            continue
        ic, p_value = spearmanr(group["pred"], group["actual"])
        results.append({
            "date": date,
            "ic": ic,
            "p_value": p_value,
            "n_stocks": len(group),
        })
    return pd.DataFrame(results)


def decile_analysis(pred_returns: pd.Series, actual_returns: pd.Series,
                    dates: pd.Series, n_quantiles: int = 10,
                    min_stocks: int = 20) -> dict:
    """Compute mean actual return by predicted-return decile, cross-sectionally."""
    df = pd.DataFrame({"pred": pred_returns, "actual": actual_returns, "date": dates})
    decile_returns = {i: [] for i in range(1, n_quantiles + 1)}
    ls_spreads = []
    positive_ls_dates = 0
    total_dates = 0

    for date, group in df.groupby("date"):
        if len(group) < min_stocks:
            continue
        total_dates += 1
        group = group.copy()
        try:
            group["decile"] = pd.qcut(group["pred"].rank(method="first"),
                                      n_quantiles, labels=range(1, n_quantiles + 1))
        except ValueError:
            continue

        for decile, dgroup in group.groupby("decile", observed=True):
            decile_returns[int(decile)].append(dgroup["actual"].mean())

        top = group[group["decile"] == n_quantiles]["actual"].mean()
        bottom = group[group["decile"] == 1]["actual"].mean()
        spread = top - bottom
        ls_spreads.append(spread)
        if spread > 0:
            positive_ls_dates += 1

    return {
        "decile_mean_returns_pct": {
            f"d{i}": float(np.mean(decile_returns[i]) * 100) if decile_returns[i] else None
            for i in range(1, n_quantiles + 1)
        },
        "long_short_spread_pct": float(np.mean(ls_spreads) * 100) if ls_spreads else None,
        "long_short_spread_std_pct": float(np.std(ls_spreads) * 100) if ls_spreads else None,
        "positive_ls_dates_pct": float(positive_ls_dates / total_dates * 100) if total_dates else None,
        "total_dates": total_dates,
    }


def demeaning_analysis(pred_prices: pd.Series, actual_prices: pd.Series,
                       naive_prices: pd.Series, dates: pd.Series) -> dict:
    """Measure market-level bias before and after cross-sectional demeaning."""
    pred_ret = (pred_prices - naive_prices) / naive_prices
    actual_ret = (actual_prices - naive_prices) / naive_prices

    raw_bias = float(pred_ret.mean() - actual_ret.mean())
    raw_bias_pct = float(raw_bias * 100)

    # Demean: remove cross-sectional mean on each date
    df = pd.DataFrame({"pred_ret": pred_ret, "actual_ret": actual_ret, "date": dates})
    demeaned_pred = df.groupby("date")["pred_ret"].transform(lambda x: x - x.mean())
    demeaned_actual = df.groupby("date")["actual_ret"].transform(lambda x: x - x.mean())

    demeaned_bias = float(demeaned_pred.mean() - demeaned_actual.mean())
    demeaned_bias_pct = float(demeaned_bias * 100)

    return {
        "raw_bias_pct": raw_bias_pct,
        "demeaned_bias_pct": demeaned_bias_pct,
        "bias_reduction_pct": float((1 - abs(demeaned_bias) / (abs(raw_bias) + 1e-12)) * 100),
    }


def regime_ic(pred_returns: pd.Series, actual_returns: pd.Series,
              regimes: pd.Series, dates: pd.Series,
              min_stocks: int = 10) -> dict:
    """Compute IC grouped by market regime."""
    df = pd.DataFrame({
        "pred": pred_returns, "actual": actual_returns,
        "regime": regimes, "date": dates,
    })
    result = {}
    for regime, rgroup in df.groupby("regime"):
        ics = []
        for date, dgroup in rgroup.groupby("date"):
            if len(dgroup) < min_stocks:
                continue
            ic, _ = spearmanr(dgroup["pred"], dgroup["actual"])
            ics.append(ic)
        if len(ics) >= 5:
            result[str(regime)] = {
                "mean_ic": float(np.mean(ics)),
                "std_ic": float(np.std(ics)),
                "ic_ir": float(np.mean(ics) / (np.std(ics) + 1e-12)),
                "n_dates": len(ics),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Daily corpus Parquet")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embargo-days", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--horizons", default="1,2,5,10")
    args = parser.parse_args()

    config = DailyConfig(parquet_path=args.data)
    frame = pd.read_parquet(args.data)
    prepared = filter_sufficient_history(prepare_daily_frame(frame, config), config)
    train, _, test, split_report = purged_splits(prepared, config, args.embargo_days)

    encoders = make_daily_encoders(daily_categorical_manifest(prepared))
    dataset = build_daily_dataset(test, config, encoders)
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=0)
    print(f"[ranking] test windows: {len(dataset):,}", flush=True)

    model = TemporalFusionTransformer.load_from_checkpoint(
        args.checkpoint, map_location="cpu"
    ).eval()
    quantiles = list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles)
    median_idx = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))

    with torch.no_grad():
        result = model.predict(loader, mode="quantiles", return_x=True)
    prediction = result.output if hasattr(result, "output") else result[0]
    x = result.x if hasattr(result, "x") else result[1]

    pred = _to_numpy(prediction).astype("float64")
    actual = _to_numpy(x["decoder_target"]).astype("float64")
    encoder_target = _to_numpy(x["encoder_target"]).astype("float64")
    naive = np.repeat(encoder_target[:, -1, None], actual.shape[1], axis=1)

    # Get company IDs and dates from the dataset index
    # The dataset index maps each window to (company_id, time_idx)
    index_df = dataset.decoded_index
    company_ids = index_df["company_id"].values if "company_id" in index_df else None

    # Map time_idx back to dates from the test frame
    time_to_date = test.drop_duplicates("time_idx").set_index("time_idx")["date"].to_dict()

    # The time_idx in decoded_index is the LAST encoder time_idx; the prediction
    # starts from the next time step.
    encoder_time_idx = index_df["time_idx"].values if "time_idx" in index_df else None

    wanted = [int(h) for h in args.horizons.split(",")]
    report = {
        "checkpoint": str(args.checkpoint),
        "test_windows": len(dataset),
        "test_range": split_report["date_ranges"]["test"],
        "companies": int(test["company_id"].nunique()),
        "quantiles": quantiles,
        "horizons_evaluated": wanted,
        "by_horizon": {},
    }

    for h_idx, h in enumerate(wanted):
        step = h - 1  # horizons are 1-indexed, array is 0-indexed
        if step >= pred.shape[1]:
            print(f"[ranking] horizon h{h} (step {step}) exceeds prediction length "
                  f"({pred.shape[1]}), skipping", flush=True)
            continue

        pred_prices = pred[:, step, median_idx]
        actual_prices = actual[:, step]
        naive_prices = naive[:, step]

        # Convert to returns relative to naive (last observed close)
        pred_returns = (pred_prices - naive_prices) / (naive_prices + 1e-9)
        actual_returns = (actual_prices - naive_prices) / (naive_prices + 1e-9)

        # Assign each window a "forecast date" — the last encoder day
        if encoder_time_idx is not None:
            forecast_dates = pd.Series(encoder_time_idx).map(time_to_date)
        else:
            forecast_dates = pd.Series(range(len(pred_prices)))

        # Get regime labels for the forecast date (from the last encoder row)
        regimes = None
        if "market_regime" in test.columns and encoder_time_idx is not None:
            regime_map = test.drop_duplicates("time_idx").set_index("time_idx")
            if "market_regime" in regime_map.columns:
                regimes = pd.Series(encoder_time_idx).map(
                    regime_map["market_regime"].to_dict()
                )

        pred_s = pd.Series(pred_returns, name="pred")
        actual_s = pd.Series(actual_returns, name="actual")
        date_s = pd.Series(forecast_dates.values, name="date")

        # 1. Cross-sectional IC
        ic_df = cross_sectional_ic(pred_s, actual_s, date_s)
        mean_ic = float(ic_df["ic"].mean()) if len(ic_df) else 0.0
        std_ic = float(ic_df["ic"].std()) if len(ic_df) else 1.0
        ic_ir = mean_ic / (std_ic + 1e-12)
        t_stat = ic_ir * np.sqrt(len(ic_df)) if len(ic_df) else 0.0
        pct_positive_ic = float((ic_df["ic"] > 0).mean() * 100) if len(ic_df) else 0.0

        # 2. Decile analysis
        deciles = decile_analysis(pred_s, actual_s, date_s)

        # 3. Demeaning
        demean = demeaning_analysis(
            pd.Series(pred_prices), pd.Series(actual_prices),
            pd.Series(naive_prices), date_s
        )

        # 4. Regime IC
        regime_result = {}
        if regimes is not None:
            regime_result = regime_ic(pred_s, actual_s, regimes, date_s)

        horizon_report = {
            "ic_mean": mean_ic,
            "ic_std": std_ic,
            "ic_ir": ic_ir,
            "t_stat": t_stat,
            "pct_positive_ic": pct_positive_ic,
            "n_dates": len(ic_df),
            "deciles": deciles,
            "demeaning": demean,
            "regime_ic": regime_result,
        }
        report["by_horizon"][f"h{h}"] = horizon_report

        # Print headline
        print(f"\n{'='*80}")
        print(f"  HORIZON h{h} ({h}-day ahead)")
        print(f"{'='*80}")
        print(f"  IC          = {mean_ic:+.4f}")
        print(f"  IC IR       = {ic_ir:+.4f}")
        print(f"  t-stat      = {t_stat:+.3f}")
        print(f"  IC > 0      = {pct_positive_ic:.1f}%")
        print(f"  dates       = {len(ic_df)}")
        if deciles["long_short_spread_pct"] is not None:
            print(f"  L/S spread  = {deciles['long_short_spread_pct']:+.3f}%")
            print(f"  L/S > 0     = {deciles['positive_ls_dates_pct']:.1f}%")
        print(f"  raw bias    = {demean['raw_bias_pct']:+.4f}%")
        print(f"  demeaned    = {demean['demeaned_bias_pct']:+.4f}%")
        print(f"  bias reduc. = {demean['bias_reduction_pct']:.1f}%")
        if deciles["decile_mean_returns_pct"]:
            d_returns = deciles["decile_mean_returns_pct"]
            top = d_returns.get("d10")
            bot = d_returns.get("d1")
            if top is not None and bot is not None:
                print(f"  top decile  = {top:+.3f}%")
                print(f"  bot decile  = {bot:+.3f}%")
        if regime_result:
            print("  regime IC:")
            for regime, rdata in sorted(regime_result.items()):
                print(f"    {regime:20s}: IC={rdata['mean_ic']:+.3f}  "
                      f"IR={rdata['ic_ir']:+.3f}  n={rdata['n_dates']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ranking] written: {args.output}")


if __name__ == "__main__":
    main()
