"""Tests for the strategic feature export (Phase 3 output layer).

The CDF interpolation and the direction split are the parts that can be wrong
without anything crashing, so they carry most of the weight here. Cases with a
known closed-form answer are used wherever possible rather than golden values
copied out of a run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


# --- CDF interpolation ------------------------------------------------------

def test_probability_at_a_quantile_returns_that_level() -> None:
    """Evaluated exactly at the k-th quantile, the CDF must return level k.
    This is the definition, and it pins the interpolation to the right axis."""
    from branch_b.export_features import probability_at_or_below

    values = np.array([[90.0, 95.0, 100.0, 105.0, 110.0]])
    for value, level in zip(values[0], LEVELS):
        result = probability_at_or_below(values, LEVELS, np.array([value]))
        np.testing.assert_allclose(result, [level], atol=1e-12)


def test_probability_is_monotonic_and_bounded() -> None:
    """A CDF never decreases and never leaves [0, 1] -- including far outside
    the quantile range, where the extrapolation could otherwise run away."""
    from branch_b.export_features import probability_at_or_below

    values = np.tile(np.array([90.0, 95.0, 100.0, 105.0, 110.0]), (9, 1))
    thresholds = np.array([-1e6, 0.0, 50.0, 90.0, 100.0, 110.0, 200.0, 1e6, 1e12])
    probabilities = probability_at_or_below(values, LEVELS, thresholds)
    assert (probabilities >= 0.0).all() and (probabilities <= 1.0).all()
    assert (np.diff(probabilities) >= -1e-12).all(), "CDF decreased"
    assert probabilities[0] == 0.0 and probabilities[-1] == 1.0


def test_probability_midpoint_interpolates_linearly() -> None:
    """Halfway between the 0.25 and 0.5 quantiles must read 0.375, not the
    clamped 0.25 that a naive np.interp-only implementation would give."""
    from branch_b.export_features import probability_at_or_below

    values = np.array([[90.0, 95.0, 100.0, 105.0, 110.0]])
    result = probability_at_or_below(values, LEVELS, np.array([97.5]))
    np.testing.assert_allclose(result, [0.375], atol=1e-12)


def test_probability_below_the_tail_keeps_falling() -> None:
    """Clamping to the outer level would assert P >= 0.1 for ANY threshold
    below the 10th percentile, however far below -- false confidence exactly
    where the model knows least. Distance into the tail must still matter."""
    from branch_b.export_features import probability_at_or_below

    values = np.tile(np.array([90.0, 95.0, 100.0, 105.0, 110.0]), (2, 1))
    near, far = probability_at_or_below(values, LEVELS, np.array([89.0, 70.0]))
    assert near < 0.1, "just below the 10th percentile should read under 0.1"
    assert far < near, "further into the tail must be less likely"


def test_probability_rejects_mismatched_levels() -> None:
    from branch_b.export_features import probability_at_or_below

    with pytest.raises(ValueError, match="quantile values"):
        probability_at_or_below(np.array([[1.0, 2.0, 3.0]]), LEVELS, np.array([2.0]))


# --- direction split --------------------------------------------------------

def test_direction_probabilities_sum_to_one_and_are_bounded() -> None:
    from branch_b.export_features import direction_probabilities

    rng = np.random.default_rng(11)
    centres = rng.uniform(50, 5000, 200)
    spreads = rng.uniform(0.001, 0.05, 200)
    values = centres[:, None] * (1.0 + spreads[:, None] * np.array([-1.6, -0.7, 0.0, 0.7, 1.6]))
    probabilities = direction_probabilities(values, LEVELS, centres, neutral_band=0.001)

    total = probabilities["bear"] + probabilities["neutral"] + probabilities["bull"]
    np.testing.assert_allclose(total, 1.0, atol=1e-9)
    for part in probabilities.values():
        assert (part >= 0.0).all() and (part <= 1.0).all()


def test_symmetric_forecast_is_balanced() -> None:
    """A forecast centred exactly on the reference must not lean either way."""
    from branch_b.export_features import direction_probabilities

    reference = np.array([100.0])
    values = np.array([[98.0, 99.0, 100.0, 101.0, 102.0]])
    probabilities = direction_probabilities(values, LEVELS, reference, neutral_band=0.001)
    np.testing.assert_allclose(probabilities["bull"], probabilities["bear"], atol=1e-12)


def test_shifted_forecast_leans_the_right_way() -> None:
    """Sanity of sign: a distribution sitting above the reference is bullish."""
    from branch_b.export_features import direction_probabilities

    reference = np.array([100.0, 100.0])
    values = np.array([
        [103.0, 104.0, 105.0, 106.0, 107.0],   # entirely above
        [93.0, 94.0, 95.0, 96.0, 97.0],        # entirely below
    ])
    probabilities = direction_probabilities(values, LEVELS, reference, neutral_band=0.001)
    assert probabilities["bull"][0] > 0.9 and probabilities["bear"][0] < 0.1
    assert probabilities["bear"][1] > 0.9 and probabilities["bull"][1] < 0.1


def test_wider_neutral_band_absorbs_direction() -> None:
    """The band is what stops "bullish" meaning "up by any amount at all".
    Widening it must move mass into neutral, not leave the split unchanged."""
    from branch_b.export_features import direction_probabilities

    reference = np.array([100.0])
    values = np.array([[98.0, 99.0, 100.0, 101.0, 102.0]])
    narrow = direction_probabilities(values, LEVELS, reference, neutral_band=0.001)
    wide = direction_probabilities(values, LEVELS, reference, neutral_band=0.02)
    assert wide["neutral"][0] > narrow["neutral"][0]
    assert wide["bull"][0] < narrow["bull"][0]


def test_direction_rejects_invalid_band() -> None:
    from branch_b.export_features import direction_probabilities

    with pytest.raises(ValueError, match="neutral_band"):
        direction_probabilities(np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]), LEVELS,
                                np.array([3.0]), neutral_band=1.5)


# --- row assembly -----------------------------------------------------------

def _index_frame(n: int, start_time_idx: int = 241) -> pd.DataFrame:
    return pd.DataFrame({
        "company_id": [f"co{i:02d}" for i in range(n)],
        "series_id": [f"co{i:02d}::2024-01-02" for i in range(n)],
        "time_idx": [start_time_idx] * n,
    })


def test_build_feature_rows_shape_and_timestamps() -> None:
    """One row per (sample, horizon), with wall-clock times reconstructed from
    time_idx -- which IS minutes since the 09:15 session open."""
    from branch_b.export_features import build_feature_rows

    samples, steps = 4, 60
    rng = np.random.default_rng(3)
    centres = rng.uniform(100, 200, samples)
    quantiles = centres[:, None, None] * (1.0 + 0.01 * np.array([-1.6, -0.7, 0.0, 0.7, 1.6]))
    quantiles = np.repeat(quantiles, steps, axis=1)

    rows = build_feature_rows(
        quantiles, centres, _index_frame(samples), list(LEVELS), [15, 60],
        neutral_band=0.001, symbol_by_company={f"co{i:02d}": f"SYM{i}" for i in range(samples)},
        regime_by_key={(f"co{i:02d}::2024-01-02", 240): "trending_up" for i in range(samples)},
    )

    assert len(rows) == samples * 2
    assert set(rows["horizon_minutes"]) == {15, 60}
    assert rows["symbol"].tolist()[:4] == ["SYM0", "SYM1", "SYM2", "SYM3"]
    assert (rows["regime_at_origin"] == "trending_up").all()
    # time_idx 241 => first forecast step; origin is the last encoder bar at 240
    # minutes past 09:15 = 13:15. Horizon 15 lands at 13:30.
    first = rows[rows.horizon_minutes == 15].iloc[0]
    assert first["forecast_origin"] == pd.Timestamp("2024-01-02 13:15")
    assert first["target_time"] == pd.Timestamp("2024-01-02 13:30")
    for column in ("q10", "q25", "q50", "q75", "q90", "expected_return",
                   "interval_80_width", "direction", "direction_confidence"):
        assert column in rows.columns


def test_build_feature_rows_repairs_quantile_crossing() -> None:
    """Nothing in a pinball loss forbids the 0.75 head printing below the 0.5
    head. Unsorted quantiles would make the CDF run backwards, so they are
    sorted -- and the repair is counted, not hidden."""
    from branch_b.export_features import build_feature_rows

    crossed = np.array([[[110.0, 90.0, 100.0, 105.0, 95.0]]])  # deliberately scrambled
    rows = build_feature_rows(crossed, np.array([100.0]), _index_frame(1), list(LEVELS),
                              [1], 0.001, {}, {})
    values = rows[["q10", "q25", "q50", "q75", "q90"]].iloc[0].to_numpy()
    assert (np.diff(values) >= 0).all(), "quantiles left unsorted"
    assert rows.attrs["quantile_crossings_repaired"] > 0


def test_symmetric_forecast_labels_neutral_not_a_coin_flip() -> None:
    """With equal mass either side there is no directional edge. argmax alone
    would pick a side on floating-point noise, making the label flip between
    adjacent horizons while the forecast is unchanged -- manufactured signal."""
    from branch_b.export_features import build_feature_rows

    steps = 4
    reference = np.array([3200.0])
    quantiles = np.zeros((1, steps, 5))
    for step in range(steps):
        spread = 0.002 * np.sqrt(step + 1)
        quantiles[0, step] = 3200.0 * (1 + spread * np.array([-1.28, -0.67, 0.0, 0.67, 1.28]))

    rows = build_feature_rows(quantiles, reference, _index_frame(1), list(LEVELS),
                              list(range(1, steps + 1)), 0.001, {}, {})
    assert (rows["direction"] == "neutral").all(), rows[
        ["horizon_minutes", "probability_bear", "probability_bull", "direction"]]


def test_build_feature_rows_rejects_horizon_beyond_forecast() -> None:
    """Asking for minute 90 of a 60-minute forecast must fail loudly rather
    than silently reporting the last available step."""
    from branch_b.export_features import build_feature_rows

    quantiles = np.ones((1, 60, 5)) * 100.0
    with pytest.raises(ValueError, match="outside the checkpoint"):
        build_feature_rows(quantiles, np.array([100.0]), _index_frame(1), list(LEVELS),
                           [90], 0.001, {}, {})


def test_expected_return_is_scale_free() -> None:
    """Two companies with identical percentage forecasts at very different
    price levels must produce the same expected_return -- an absolute rupee
    delta would not be comparable across them."""
    from branch_b.export_features import build_feature_rows

    reference = np.array([20.0, 20000.0])
    quantiles = reference[:, None, None] * (1.0 + np.array([-0.02, -0.01, 0.01, 0.02, 0.03]))
    rows = build_feature_rows(quantiles, reference, _index_frame(2), list(LEVELS),
                              [1], 0.001, {}, {})
    np.testing.assert_allclose(rows["expected_return"].to_numpy()[0],
                               rows["expected_return"].to_numpy()[1], atol=1e-12)
    np.testing.assert_allclose(rows["interval_80_width"].to_numpy()[0],
                               rows["interval_80_width"].to_numpy()[1], atol=1e-12)
