"""Calibration primitives: conformal intervals and isotonic direction.

The properties asserted here are the ones that make the experiment meaningful:
conformal must reach its nominal coverage on exchangeable data (and be allowed
to SHRINK an over-wide interval), and isotonic calibration must not manufacture
discrimination -- AUC has to survive it unchanged.
"""
import numpy as np
import pytest

from branch_b.calibrate import (IsotonicProbabilityCalibrator, apply_conformal, auc_score,
                                brier_score, conformal_offset, conformity_scores, coverage,
                                expected_calibration_error, probability_above)

LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)


def test_conformity_score_sign_says_inside_or_outside():
    lower, upper = np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])
    actual = np.array([5.0, -3.0, 14.0])
    scores = conformity_scores(lower, upper, actual)
    assert scores[0] < 0                          # inside
    assert scores[1] == pytest.approx(3.0)        # 3 below the floor
    assert scores[2] == pytest.approx(4.0)        # 4 above the ceiling


def test_conformal_reaches_nominal_coverage_on_exchangeable_data():
    """The guarantee: fit on one sample, hold on another from the same law."""
    rng = np.random.default_rng(0)
    n = 4000
    # Deliberately far too narrow: a +/-0.2 band on unit-normal noise.
    fit_truth, test_truth = rng.normal(0, 1, n), rng.normal(0, 1, n)
    lower, upper = np.full(n, -0.2), np.full(n, 0.2)

    assert coverage(lower, upper, test_truth) < 0.25      # starts badly

    offset = conformal_offset(lower, upper, fit_truth, alpha=0.20)
    new_lower, new_upper = apply_conformal(lower, upper, offset)
    assert coverage(new_lower, new_upper, test_truth) == pytest.approx(0.80, abs=0.03)


def test_conformal_shrinks_an_over_wide_interval():
    """A negative offset is a valid outcome, not a bug."""
    rng = np.random.default_rng(1)
    n = 4000
    fit_truth, test_truth = rng.normal(0, 1, n), rng.normal(0, 1, n)
    lower, upper = np.full(n, -8.0), np.full(n, 8.0)      # absurdly wide

    assert coverage(lower, upper, test_truth) > 0.99
    offset = conformal_offset(lower, upper, fit_truth, alpha=0.20)
    assert offset < 0
    new_lower, new_upper = apply_conformal(lower, upper, offset)
    assert coverage(new_lower, new_upper, test_truth) == pytest.approx(0.80, abs=0.03)
    assert (new_upper - new_lower).mean() < (upper - lower).mean()


def test_apply_conformal_never_returns_an_inverted_interval():
    lower, upper = np.array([0.0, 1.0]), np.array([1.0, 2.0])
    new_lower, new_upper = apply_conformal(lower, upper, offset=50.0)  # huge shrink
    assert (new_lower <= new_upper).all()


def test_isotonic_calibration_preserves_auc():
    """The central guarantee: calibration fixes location, never ranking."""
    rng = np.random.default_rng(2)
    n = 3000
    label = rng.binomial(1, 0.35, n)
    # Informative but badly located: shifted far above the true base rate.
    raw = np.clip(0.55 + 0.25 * label + rng.normal(0, 0.15, n), 0.0, 1.0)

    before = auc_score(raw, label)
    calibrated = IsotonicProbabilityCalibrator().fit(raw, label).transform(raw)
    after = auc_score(calibrated, label)

    assert before > 0.6                                  # genuinely discriminative
    assert after == pytest.approx(before, abs=0.01)      # ranking survives


def test_isotonic_calibration_moves_mean_probability_toward_base_rate():
    rng = np.random.default_rng(3)
    n = 3000
    label = rng.binomial(1, 0.30, n)
    raw = np.clip(0.62 + rng.normal(0, 0.08, n), 0.0, 1.0)   # confidently wrong level

    calibrator = IsotonicProbabilityCalibrator().fit(raw, label)
    calibrated = calibrator.transform(raw)

    assert abs(calibrated.mean() - label.mean()) < abs(raw.mean() - label.mean())
    assert brier_score(calibrated, label) <= brier_score(raw, label)
    assert expected_calibration_error(calibrated, label) < expected_calibration_error(raw, label)


def test_probability_above_is_consistent_with_the_median():
    """P(up) > 0.5 exactly when the median exceeds the reference."""
    values = np.array([[90.0, 95.0, 100.0, 105.0, 110.0],
                       [90.0, 95.0, 100.0, 105.0, 110.0]])
    reference = np.array([98.0, 102.0])
    probability = probability_above(values, LEVELS, reference)
    assert probability[0] > 0.5      # reference below the median
    assert probability[1] < 0.5      # reference above the median


def test_auc_is_half_for_a_constant_prediction():
    label = np.array([0, 1, 0, 1, 1, 0])
    assert auc_score(np.full(6, 0.7), label) == pytest.approx(0.5)


def test_metrics_reward_a_perfect_forecast():
    label = np.array([0, 0, 1, 1])
    perfect = np.array([0.0, 0.0, 1.0, 1.0])
    assert brier_score(perfect, label) == pytest.approx(0.0)
    assert expected_calibration_error(perfect, label) == pytest.approx(0.0)
    assert auc_score(perfect, label) == pytest.approx(1.0)
