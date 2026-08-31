"""Market regime and breakdown analysis for Branch C."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from branch_c.evaluation.metrics import calculate_financial_metrics


def analyze_by_volatility_regime(
    predictions: np.ndarray,
    actuals: np.ndarray,
    volatilities: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Evaluate performance partitioned into Low, Medium, and High Volatility terciles."""
    q33 = np.percentile(volatilities, 33.3)
    q66 = np.percentile(volatilities, 66.6)

    low_mask = volatilities <= q33
    mid_mask = (volatilities > q33) & (volatilities <= q66)
    high_mask = volatilities > q66

    return {
        "low_volatility": calculate_financial_metrics(predictions[low_mask], actuals[low_mask]),
        "mid_volatility": calculate_financial_metrics(predictions[mid_mask], actuals[mid_mask]),
        "high_volatility": calculate_financial_metrics(predictions[high_mask], actuals[high_mask]),
    }


def analyze_by_market_trend(
    predictions: np.ndarray,
    actuals: np.ndarray,
    benchmark_returns: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Evaluate performance partitioned into Bull (market > +1%), Bear (market < -1%), and Flat regimes."""
    bull_mask = benchmark_returns > 0.01
    bear_mask = benchmark_returns < -0.01
    flat_mask = ~bull_mask & ~bear_mask

    return {
        "bull_regime": calculate_financial_metrics(predictions[bull_mask], actuals[bull_mask]),
        "bear_regime": calculate_financial_metrics(predictions[bear_mask], actuals[bear_mask]),
        "flat_regime": calculate_financial_metrics(predictions[flat_mask], actuals[flat_mask]),
    }
