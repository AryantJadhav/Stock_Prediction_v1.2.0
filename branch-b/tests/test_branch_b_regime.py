"""Tests for the 8-state market regime (Phase 5).

The two things that could go silently wrong here are precedence (several states
can apply to one bar, and only one may win) and causality (volatility is graded
against a trailing window, which is easy to get subtly wrong by one bar).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _groups(n: int, name: str = "co") -> pd.Series:
    return pd.Series([name] * n)


# --- taxonomy shape ---------------------------------------------------------

def test_regime_labels_are_symmetric_and_unique() -> None:
    """The requested list gave two grades of bullish but only one of bearish.
    That asymmetry would teach the model that up-moves deserve finer resolution
    than down-moves, so the bear side is split to mirror the bull side."""
    from branch_b.regime import REGIME_LABELS

    assert len(REGIME_LABELS) == len(set(REGIME_LABELS)), "duplicate label"
    for suffix in ("bull", "bear"):
        grades = [label for label in REGIME_LABELS if label.endswith(suffix)]
        assert sorted(grades) == sorted([f"strong_{suffix}", f"weak_{suffix}"])
    for required in ("sideways", "high_volatility", "low_volatility", "transition"):
        assert required in REGIME_LABELS


def test_every_row_gets_a_label_from_the_vocabulary() -> None:
    from branch_b.regime import REGIME_LABELS, classify_market_regime

    rng = np.random.default_rng(3)
    n = 400
    trend = pd.Series(rng.normal(0, 0.05, n))
    volatility = pd.Series(np.abs(rng.normal(0.01, 0.01, n)))
    labels = classify_market_regime(trend, volatility, _groups(n))
    assert labels.notna().all()
    assert set(labels.unique()) <= set(REGIME_LABELS)


# --- trend grading ----------------------------------------------------------

def test_trend_thresholds_grade_both_directions_identically() -> None:
    from branch_b.regime import classify_market_regime

    trend = pd.Series([0.05, 0.02, 0.0, -0.02, -0.05])
    flat_volatility = pd.Series([0.01] * 5)
    # This series crosses zero, so the transition rule would legitimately fire
    # and outrank the trend grade -- correct behaviour, but it would stop this
    # test from measuring the trend axis at all. A lookback longer than the
    # series makes the "sign N bars ago" comparison undefined, disabling that
    # rule without weakening it.
    labels = classify_market_regime(trend, flat_volatility, _groups(5),
                                    weak_trend=0.01, strong_trend=0.03,
                                    volatility_window=4, transition_lookback=99)
    assert labels.tolist() == ["strong_bull", "weak_bull", "sideways", "weak_bear", "strong_bear"]


def test_rejects_inverted_thresholds() -> None:
    from branch_b.regime import classify_market_regime

    trend, volatility = pd.Series([0.0]), pd.Series([0.0])
    with pytest.raises(ValueError, match="weak_trend <= strong_trend"):
        classify_market_regime(trend, volatility, _groups(1), weak_trend=0.05, strong_trend=0.01)
    with pytest.raises(ValueError, match="low < high"):
        classify_market_regime(trend, volatility, _groups(1), low_quantile=0.9, high_quantile=0.1)


# --- precedence -------------------------------------------------------------

def test_volatility_outranks_trend() -> None:
    """A bar can be both strongly trending and abnormally volatile. Volatility
    wins: when movement is dominated by noise the direction is not reliable,
    and reporting 'strong_bull' there would overstate confidence."""
    from branch_b.regime import classify_market_regime

    n = 80
    trend = pd.Series([0.10] * n)                      # strongly bullish throughout
    volatility = pd.Series([0.01] * (n - 1) + [5.0])   # final bar is wildly volatile
    labels = classify_market_regime(trend, volatility, _groups(n), volatility_window=20)
    assert labels.iloc[-2] == "strong_bull"
    assert labels.iloc[-1] == "high_volatility"


def test_transition_outranks_everything() -> None:
    from branch_b.regime import classify_market_regime

    n = 60
    trend = pd.Series([0.10] * 40 + [-0.10] * (n - 40))  # hard sign flip at 40
    volatility = pd.Series([0.01] * n)
    labels = classify_market_regime(trend, volatility, _groups(n),
                                    volatility_window=20, transition_lookback=3)
    assert labels.iloc[39] == "strong_bull"
    assert labels.iloc[40] == "transition", "the sign flip must be flagged"
    # Once the lookback has passed, the new trend asserts itself.
    assert labels.iloc[45] == "strong_bear"


def test_single_bar_wobble_does_not_flag_a_run_of_transitions() -> None:
    """Comparing against the sign `lookback` bars ago (not the previous bar)
    means one bar crossing zero does not mark everything after it."""
    from branch_b.regime import classify_market_regime

    n = 60
    trend = pd.Series([0.10] * n)
    trend.iloc[30] = -0.10                      # a single-bar dip
    volatility = pd.Series([0.01] * n)
    labels = classify_market_regime(trend, volatility, _groups(n),
                                    volatility_window=20, transition_lookback=3)
    assert (labels.iloc[36:] == "strong_bull").all(), "wobble contaminated later bars"


# --- causality --------------------------------------------------------------

def test_volatility_grading_is_causal() -> None:
    """The rolling quantile is shifted by one bar. Without the shift a bar
    would help decide whether it was itself extreme -- lookahead a backtest
    would silently reward."""
    from branch_b.regime import classify_market_regime

    n = 60
    trend = pd.Series([0.0] * n)
    volatility = pd.Series([0.01] * n)
    base = classify_market_regime(trend, volatility, _groups(n), volatility_window=20)

    # Change only the FINAL bar; nothing before it may move.
    spiked = volatility.copy()
    spiked.iloc[-1] = 99.0
    after = classify_market_regime(trend, spiked, _groups(n), volatility_window=20)
    assert base.iloc[:-1].tolist() == after.iloc[:-1].tolist(), "a future bar changed the past"


def test_truncating_the_future_leaves_labels_unchanged() -> None:
    from branch_b.regime import classify_market_regime

    rng = np.random.default_rng(11)
    n = 200
    trend = pd.Series(rng.normal(0, 0.03, n))
    volatility = pd.Series(np.abs(rng.normal(0.01, 0.005, n)))
    full = classify_market_regime(trend, volatility, _groups(n), volatility_window=30)
    partial = classify_market_regime(trend.iloc[:120], volatility.iloc[:120],
                                     _groups(120), volatility_window=30)
    assert full.iloc[:120].tolist() == partial.tolist()


def test_grouping_isolates_companies() -> None:
    """One company's volatility must never grade another's."""
    from branch_b.regime import classify_market_regime

    n = 60
    trend = pd.Series([0.0] * (2 * n))
    calm = [0.01] * n
    wild = [5.0] * n
    volatility = pd.Series(calm + wild)
    groups = pd.Series(["calm"] * n + ["wild"] * n)
    labels = classify_market_regime(trend, volatility, groups, volatility_window=20)
    # The wild company is uniformly wild, so relative to ITS OWN history it is
    # not extreme -- it must not be labelled high_volatility just for being
    # louder than the other company.
    assert (labels.iloc[n + 25:] == "sideways").all()


# --- predicted regime -------------------------------------------------------

def test_forecast_regime_grades_expected_move() -> None:
    from branch_b.regime import forecast_regime

    expected = np.array([0.01, 0.003, 0.0, -0.003, -0.01])
    tight = np.full(5, 0.008)
    labels = forecast_regime(expected, tight, weak_move=0.002, strong_move=0.006,
                             tight_interval=0.004, wide_interval=0.02)
    assert list(labels) == ["strong_bull", "weak_bull", "sideways", "weak_bear", "strong_bear"]


def test_forecast_regime_uncertainty_outranks_direction() -> None:
    """A wide interval means the model does not know; reporting a direction
    there would dress up uncertainty as a view."""
    from branch_b.regime import forecast_regime

    labels = forecast_regime(np.array([0.05, 0.05]), np.array([0.001, 0.5]))
    assert labels[0] == "low_volatility"
    assert labels[1] == "high_volatility"


def test_forecast_regime_has_no_transition_state() -> None:
    """A transition is defined relative to a past, and a single forecast has
    none. It is derived in export_features by comparing against the origin."""
    from branch_b.regime import forecast_regime

    rng = np.random.default_rng(5)
    labels = forecast_regime(rng.normal(0, 0.02, 500), np.abs(rng.normal(0.01, 0.01, 500)))
    assert "transition" not in set(labels)


def test_forecast_regime_rejects_invalid_thresholds() -> None:
    from branch_b.regime import forecast_regime

    with pytest.raises(ValueError, match="weak_move <= strong_move"):
        forecast_regime(np.array([0.0]), np.array([0.01]), weak_move=0.9, strong_move=0.1)
    with pytest.raises(ValueError, match="tight < wide"):
        forecast_regime(np.array([0.0]), np.array([0.01]), tight_interval=0.5, wide_interval=0.01)


# --- wiring -----------------------------------------------------------------

def test_both_models_register_market_regime() -> None:
    from branch_b import daily as daily_module
    from branch_b import data as data_module

    assert "market_regime" in data_module.UNKNOWN_CATEGORICALS
    assert "market_regime" in daily_module.DAILY_UNKNOWN_CATEGORICALS
    # The 3-state feature must survive: existing checkpoints carry an encoder
    # fitted on its vocabulary.
    assert "price_regime" in data_module.UNKNOWN_CATEGORICALS
    assert "price_regime" in daily_module.DAILY_UNKNOWN_CATEGORICALS


def test_export_compares_like_with_like() -> None:
    """regime_at_origin is compared against forecast_regime. If the origin were
    taken from the 3-state price_regime, every row would read as a change."""
    from pathlib import Path

    source = (Path(__file__).parent.parent / "branch_b" / "export_features.py").read_text(encoding="utf-8")
    assert 'prepared["market_regime"]' in source
    assert 'prepared["price_regime"]' not in source
