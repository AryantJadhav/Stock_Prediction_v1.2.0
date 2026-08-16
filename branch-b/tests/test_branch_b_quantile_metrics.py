"""Quantile-crossing measurement, and the guarantee that export stays monotone.

The point of these tests is that sorting must not be able to hide disorder: the
metric is taken pre-sort, and it has to report disorder that sorting would
silently repair.
"""
import numpy as np
import pytest

from branch_b.evaluate import horizon_metrics, quantile_crossing_metrics

LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)


def _ordered(samples=8, steps=3):
    """Perfectly ordered quantiles: 100, 101, 102, 103, 104 at every step."""
    base = np.arange(len(LEVELS), dtype="float64") + 100.0
    return np.broadcast_to(base, (samples, steps, len(LEVELS))).copy()


def test_ordered_quantiles_report_no_crossing():
    metrics = quantile_crossing_metrics(_ordered(), LEVELS)
    assert metrics["crossing_rate"] == 0.0
    assert metrics["forecasts_with_any_crossing"] == 0.0
    assert metrics["median_forecast_change_rate"] == 0.0


def test_a_single_swap_is_counted_and_located():
    pred = _ordered(samples=4, steps=2)
    # Swap q75 and q90 on one forecast only: 1 crossed pair out of 4*2*4 = 32.
    pred[0, 0, 3], pred[0, 0, 4] = pred[0, 0, 4], pred[0, 0, 3]
    metrics = quantile_crossing_metrics(pred, LEVELS)

    assert metrics["crossing_rate"] == pytest.approx(1 / 32)
    assert metrics["forecasts_with_any_crossing"] == pytest.approx(1 / 8)
    assert metrics["crossing_rate_by_quantile_pair"]["q75_to_q90"] == pytest.approx(1 / 8)
    assert metrics["crossing_rate_by_quantile_pair"]["q10_to_q25"] == 0.0
    # The swap is at step 0, so step 1 must be clean.
    assert metrics["crossing_rate_by_horizon"][1] == 0.0


def test_median_change_rate_detects_sorting_that_rewrites_the_forecast():
    """The headline number: sorting that moves the median is not cosmetic."""
    pred = _ordered(samples=2, steps=1)
    # Push the median far below q25 so sorting must relocate it.
    pred[0, 0, 2] = 50.0
    metrics = quantile_crossing_metrics(pred, LEVELS)

    assert metrics["median_forecast_change_rate"] == pytest.approx(0.5)
    assert metrics["mean_median_forecast_shift"] > 0.0
    assert metrics["median_crossing_magnitude_pct_of_median"] > 0.0


def test_sorting_makes_export_monotone():
    """The safety mechanism itself: after sorting, no pair may decrease."""
    rng = np.random.default_rng(0)
    pred = rng.normal(100.0, 10.0, size=(64, 4, len(LEVELS)))
    assert quantile_crossing_metrics(pred, LEVELS)["crossing_rate"] > 0.0  # genuinely disordered

    ordered = np.sort(pred, axis=-1)
    assert (np.diff(ordered, axis=-1) >= 0).all()
    assert quantile_crossing_metrics(ordered, LEVELS)["crossing_rate"] == 0.0


def test_shape_and_level_mismatches_are_rejected():
    with pytest.raises(ValueError, match="samples, horizon, quantiles"):
        quantile_crossing_metrics(np.zeros((4, 5)), LEVELS)
    with pytest.raises(ValueError, match="quantiles predicted"):
        quantile_crossing_metrics(np.zeros((4, 2, 3)), LEVELS)


def test_horizon_metrics_compare_against_persistence():
    steps = 3
    # Persistence must be imperfect at every horizon, including the first --
    # otherwise naive MAE is 0 there and "beats naive" is unwinnable.
    actual = np.array([[10.5, 11.0, 12.0], [19.5, 19.0, 18.0]])
    naive = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
    # A perfect median forecast: MAE 0, so it must beat persistence everywhere.
    pred = np.zeros((2, steps, len(LEVELS)))
    for i, level in enumerate(LEVELS):
        pred[..., i] = actual + (level - 0.5) * 2.0

    rows = horizon_metrics(pred, actual, naive, LEVELS)
    assert [row["horizon"] for row in rows] == [1, 2, 3]
    for row in rows:
        assert row["mae"] == pytest.approx(0.0)
        assert row["beats_naive"] is True
        assert row["directional_accuracy"] == pytest.approx(1.0)
    # Horizon 1 is where persistence is strongest, so improvement should be
    # smallest there -- a sanity check that the comparison is per-horizon.
    assert rows[0]["naive_mae"] < rows[2]["naive_mae"]


def test_horizon_metrics_report_direction_precision_per_class():
    actual = np.array([[12.0], [8.0]])
    naive = np.array([[10.0], [10.0]])
    pred = np.zeros((2, 1, len(LEVELS)))
    for i in range(len(LEVELS)):
        pred[0, 0, i] = 11.0   # predicts up,   truth up   -> correct
        pred[1, 0, i] = 11.0   # predicts up,   truth down -> wrong
    row = horizon_metrics(pred, actual, naive, LEVELS)[0]

    assert row["bullish_predicted"] == 2
    assert row["bullish_precision"] == pytest.approx(0.5)
    assert row["bearish_predicted"] == 0
    assert row["bearish_precision"] is None
