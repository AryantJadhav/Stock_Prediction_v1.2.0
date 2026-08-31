"""Tests for the corrected cross-sectional evaluator (Phases 2, 3, 4, 10, 11).

Two things are being proven here:

  1. The corrected path measures RANKING, and specifically that it does not
     inherit the pooled evaluator's confusion between market level and stock
     selection. The `test_pooled_vs_cross_sectional_disagree` case constructs
     data where the two answers are opposite, which is the whole reason this
     module exists.

  2. A metric that cannot be computed says so. It never returns 0.0, because
     0.0 is a real measurement meaning "no skill" and must stay distinguishable
     from "never ran".
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

# Loaded straight from its file rather than via `branch_c.evaluation`, whose
# __init__ eagerly imports the torch-dependent evaluator. This module needs only
# numpy/pandas/scipy, so it stays testable on a machine without torch -- and no
# existing Branch C file has to be modified to make that true.
_spec = importlib.util.spec_from_file_location(
    "branch_c_cross_sectional_metrics",
    Path(__file__).resolve().parents[1] / "branch_c" / "evaluation" / "cross_sectional_metrics.py")
_csm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_csm)

COMPUTED, NOT_COMPUTED = _csm.COMPUTED, _csm.NOT_COMPUTED
cross_sectional_ic = _csm.cross_sectional_ic
cross_sectional_long_short = _csm.cross_sectional_long_short
directional_classification_metrics = _csm.directional_classification_metrics
evaluate_cross_sectional = _csm.evaluate_cross_sectional
return_metrics = _csm.return_metrics


def _panel(n_dates=40, n_stocks=30, ic_strength=0.8, market_drift=0.0, seed=0):
    """Synthetic panel with a known within-date signal and a controllable market move."""
    rng = np.random.default_rng(seed)
    preds, acts, stamps, ids = [], [], [], []
    for d in range(n_dates):
        signal = rng.normal(0, 1, n_stocks)
        noise = rng.normal(0, 1, n_stocks)
        realised = ic_strength * signal + np.sqrt(1 - ic_strength ** 2) * noise
        realised = realised * 0.01 + market_drift * (d - n_dates / 2) / n_dates
        preds.extend(signal * 0.01)
        acts.extend(realised)
        stamps.extend([f"2025-01-{(d % 28) + 1:02d}T09:15:00"] * n_stocks)
        ids.extend([f"stock_{i}" for i in range(n_stocks)])
    return preds, acts, stamps, ids


# ----------------------------------------------------------------- IC

def test_ic_recovers_a_known_within_date_signal():
    preds, acts, stamps, ids = _panel(ic_strength=0.8)
    result = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)

    assert result["status"] == COMPUTED
    assert result["mean_ic"] > 0.5
    assert result["ic_t_stat"] > 5
    assert result["pct_positive_ic_dates"] > 90
    assert result["n_dates"] >= 20


def test_ic_is_near_zero_when_predictions_are_noise():
    rng = np.random.default_rng(7)
    preds, acts, stamps, ids = _panel(ic_strength=0.0, seed=7)
    result = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)

    assert result["status"] == COMPUTED
    assert abs(result["mean_ic"]) < 0.15
    assert abs(result["ic_t_stat"]) < 3


def test_pooled_vs_cross_sectional_disagree_on_a_market_trend():
    """The defect this module fixes, demonstrated.

    Predictions carry NO within-date ranking signal, but both predictions and
    outcomes drift together over time. Pooled Spearman sees strong correlation;
    the date-wise IC correctly reports none.
    """
    rng = np.random.default_rng(3)
    n_dates, n_stocks = 40, 30
    preds, acts, stamps, ids = [], [], [], []
    for d in range(n_dates):
        drift = (d - n_dates / 2) * 0.01
        preds.extend(drift + rng.normal(0, 0.0005, n_stocks))
        acts.extend(drift + rng.normal(0, 0.0005, n_stocks))
        stamps.extend([f"2025-02-{(d % 28) + 1:02d}T09:15:00"] * n_stocks)
        ids.extend([f"s{i}" for i in range(n_stocks)])

    pooled = stats.spearmanr(preds, acts)[0]
    cross = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)

    assert pooled > 0.9                      # pooled: looks like a strong signal
    assert cross["status"] == COMPUTED
    assert abs(cross["mean_ic"]) < 0.2       # cross-sectional: correctly finds none


# ------------------------------------------------------- long / short

def test_long_short_uses_per_date_ranks_and_finds_the_spread():
    preds, acts, stamps, ids = _panel(ic_strength=0.8)
    result = cross_sectional_long_short(preds, acts, stamps, ids, quantile=5,
                                        min_stocks_per_date=20)

    assert result["status"] == COMPUTED
    assert result["mean_top_return"] > result["mean_bottom_return"]
    assert result["mean_long_short_spread"] > 0
    assert result["pct_positive_spread_dates"] > 80
    for row in result["per_date"]:
        assert row["bucket_size"] == row["n_stocks"] // 5


def test_decile_buckets_need_more_stocks_than_quintile():
    preds, acts, stamps, ids = _panel(n_stocks=12, ic_strength=0.8)
    quintile = cross_sectional_long_short(preds, acts, stamps, ids, 5, min_stocks_per_date=10)
    decile = cross_sectional_long_short(preds, acts, stamps, ids, 10, min_stocks_per_date=10)

    assert quintile["status"] == COMPUTED
    assert decile["status"] == NOT_COMPUTED       # 12 stocks < 10*2 required
    assert "quantile" in decile["reason"] or "stocks" in decile["reason"]


# ------------------------------------------- explicit failure, never 0.0

def test_timestamp_mismatch_reports_not_computed_not_zero():
    """The exact failure the original evaluator swallowed."""
    result = cross_sectional_ic([0.1] * 100, [0.2] * 100, ["2025-01-01"] * 50, None)

    assert result["status"] == NOT_COMPUTED
    assert "alignment mismatch" in result["reason"]
    assert "ic_ir" not in result          # must not be present at all, let alone 0.0
    assert "ic_t_stat" not in result


def test_missing_timestamps_reports_not_computed():
    result = cross_sectional_ic([0.1] * 50, [0.2] * 50, None, None)
    assert result["status"] == NOT_COMPUTED
    assert "timestamps" in result["reason"]


def test_too_few_usable_dates_reports_not_computed():
    preds, acts, stamps, ids = _panel(n_dates=2, n_stocks=30)
    result = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)
    assert result["status"] == NOT_COMPUTED
    assert "usable dates" in result["reason"]


def test_thin_cross_sections_are_skipped_and_counted():
    preds, acts, stamps, ids = _panel(n_dates=30, n_stocks=8, ic_strength=0.8)
    result = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)
    assert result["status"] == NOT_COMPUTED
    assert "fewer than 20 stocks" in result["reason"]


# ------------------------------------------------------------ direction

def test_direction_report_exposes_class_imbalance():
    """A NO_TRADE-dominated classifier can post decent raw accuracy on nothing."""
    truth = np.array([1] * 80 + [0] * 10 + [2] * 10)
    predicted = np.ones(100, dtype=int)          # always NO_TRADE
    result = directional_classification_metrics(truth, predicted)

    assert result["status"] == COMPUTED
    assert result["accuracy_pct"] == pytest.approx(80.0)
    assert result["balanced_accuracy_pct"] == pytest.approx(100.0 / 3)   # far lower
    assert result["per_class"]["UP"]["recall"] == 0.0
    assert result["per_class"]["DOWN"]["recall"] == 0.0
    assert result["majority_class_share_pct"] == pytest.approx(80.0)


def test_direction_confusion_matrix_is_consistent():
    truth = [0, 1, 2, 0, 1, 2]
    predicted = [0, 1, 2, 1, 1, 0]
    result = directional_classification_metrics(truth, predicted)
    matrix = np.array(result["confusion_matrix"])

    assert matrix.sum() == 6
    assert matrix[0, 0] == 1 and matrix[0, 1] == 1
    # correct: indices 0, 1, 2 and 4 -> 4 of 6
    assert result["accuracy_pct"] == pytest.approx(4 / 6 * 100)


def test_direction_absent_is_reported_not_assumed():
    preds, acts, stamps, ids = _panel()
    report = evaluate_cross_sectional(preds, acts, stamps, ids)
    assert report["direction"]["status"] == NOT_COMPUTED
    assert "direction_logits" in report["direction"]["reason"]


# -------------------------------------------------------------- returns

def test_return_metrics_bucket_by_realised_magnitude():
    rng = np.random.default_rng(11)
    act = np.concatenate([rng.normal(0, 0.002, 200), rng.normal(0, 0.06, 200)])
    pred = act * 0.5 + rng.normal(0, 0.001, len(act))
    result = return_metrics(pred, act)

    assert result["status"] == COMPUTED
    assert result["mae"] > 0
    assert result["pearson_r"] > 0.5
    assert result["by_realised_magnitude"]["<0.5%"]["status"] == COMPUTED
    assert result["prediction_actual_std_ratio"] < 1.0     # under-dispersed by construction


def test_return_metrics_reject_mismatched_lengths():
    result = return_metrics([0.1, 0.2], [0.1])
    assert result["status"] == NOT_COMPUTED


# ------------------------------------------------- Phase 11 cross-check

def test_matches_an_independent_reference_implementation():
    """Validate the evaluator against a from-scratch pandas/scipy calculation."""
    preds, acts, stamps, ids = _panel(n_dates=25, n_stocks=25, ic_strength=0.6, seed=5)
    produced = cross_sectional_ic(preds, acts, stamps, ids, min_stocks_per_date=20)

    import pandas as pd
    reference = pd.DataFrame({"t": pd.to_datetime(stamps), "p": preds, "a": acts})
    reference["d"] = reference["t"].dt.date
    daily = [stats.spearmanr(g["p"], g["a"])[0]
             for _, g in reference.groupby("d") if len(g) >= 20]
    daily = np.array(daily)

    assert produced["n_dates"] == len(daily)
    assert produced["mean_ic"] == pytest.approx(float(daily.mean()), abs=1e-12)
    assert produced["ic_std"] == pytest.approx(float(daily.std(ddof=1)), abs=1e-12)
    assert produced["ic_ir"] == pytest.approx(float(daily.mean() / daily.std(ddof=1)), abs=1e-12)
    expected_t = float(daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily))))
    assert produced["ic_t_stat"] == pytest.approx(expected_t, abs=1e-12)
    assert produced["pct_positive_ic_dates"] == pytest.approx(float((daily > 0).mean() * 100))
