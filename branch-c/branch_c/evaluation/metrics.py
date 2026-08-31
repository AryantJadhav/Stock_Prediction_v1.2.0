"""Financial and ML evaluation metrics for Branch C."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def calculate_financial_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
    timestamps: Optional[List[str | pd.Timestamp]] = None,
) -> Dict[str, float]:
    """Compute full suite of financial time-series metrics.

    Metrics:
      - MAE, RMSE
      - Directional Accuracy (%)
      - Pearson Correlation
      - Cross-Sectional / Time-Series Spearman Rank IC
      - IC Information Ratio (IC IR)
      - IC t-statistic
      - Percentage of Positive IC Days (%)
      - Long-Short Top vs Bottom Quintile Spread
    """
    preds = np.asarray(predictions, dtype=np.float64)
    acts = np.asarray(actuals, dtype=np.float64)

    if len(preds) == 0:
        return {}

    mae = float(np.mean(np.abs(preds - acts)))
    rmse = float(np.sqrt(np.mean((preds - acts) ** 2)))

    # Directional Accuracy (predicting sign of return)
    same_sign = (preds * acts) > 0
    zero_both = (preds == 0) & (acts == 0)
    da = float(np.mean(same_sign | zero_both) * 100.0)

    # Pearson correlation
    if len(preds) > 2 and np.std(preds) > 1e-8 and np.std(acts) > 1e-8:
        pearson_r, _ = stats.pearsonr(preds, acts)
        pearson_r = float(0.0 if np.isnan(pearson_r) else pearson_r)
    else:
        pearson_r = 0.0

    # Overall Spearman Rank IC
    if len(preds) > 2 and np.std(preds) > 1e-8 and np.std(acts) > 1e-8:
        rank_ic, _ = stats.spearmanr(preds, acts)
        rank_ic = float(0.0 if np.isnan(rank_ic) else rank_ic)
    else:
        rank_ic = 0.0

    # Daily IC analysis if timestamps provided
    ic_ir = 0.0
    t_stat = 0.0
    pct_positive_ic = 0.0

    if timestamps is not None and len(timestamps) == len(preds):
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(timestamps),
            "pred": preds,
            "actual": acts,
        })
        daily_ics: List[float] = []
        for _, group in df.groupby(df["timestamp"].dt.date):
            if len(group) >= 5 and group["pred"].std() > 1e-8 and group["actual"].std() > 1e-8:
                ic_val, _ = stats.spearmanr(group["pred"], group["actual"])
                if not np.isnan(ic_val):
                    daily_ics.append(ic_val)

        if len(daily_ics) > 2:
            mean_ic = np.mean(daily_ics)
            std_ic = np.std(daily_ics)
            ic_ir = float(mean_ic / std_ic) if std_ic > 1e-8 else 0.0
            t_stat = float(mean_ic / (std_ic / np.sqrt(len(daily_ics)))) if std_ic > 1e-8 else 0.0
            pct_positive_ic = float(np.mean(np.array(daily_ics) > 0) * 100.0)

    # Top vs Bottom Quintile Spread
    quintile_spread = 0.0
    if len(preds) >= 10:
        q_high_thresh = np.percentile(preds, 80)
        q_low_thresh = np.percentile(preds, 20)
        top_quintile_actuals = acts[preds >= q_high_thresh]
        bot_quintile_actuals = acts[preds <= q_low_thresh]
        if len(top_quintile_actuals) > 0 and len(bot_quintile_actuals) > 0:
            quintile_spread = float(np.mean(top_quintile_actuals) - np.mean(bot_quintile_actuals))

    return {
        "mae": mae,
        "rmse": rmse,
        "directional_accuracy_pct": da,
        "pearson_r": pearson_r,
        "rank_ic": rank_ic,
        "ic_ir": ic_ir,
        "ic_t_stat": t_stat,
        "pct_positive_ic_days": pct_positive_ic,
        "top_bottom_quintile_spread": quintile_spread,
        "sample_count": len(preds),
    }
