"""Post-hoc calibration for Branch B: conformal intervals and isotonic direction.

Neither touches the model. Both are fitted on the VALIDATION split and applied
unchanged to test, which is the only way the resulting numbers mean anything --
fitting on test would guarantee the answer we are trying to measure.

WHY CONFORMAL RATHER THAN A WIDTH MULTIPLIER. Scaling the interval until
coverage reaches 80% would hit the target by construction and tell us nothing.
Conformalized quantile regression (Romano, Patterson & Candes, 2019) instead
derives ONE additive offset per horizon from the empirical distribution of
conformity scores, and carries a finite-sample marginal coverage guarantee: if
the calibration and test data are exchangeable, coverage is at least 1 - alpha.
The guarantee is what makes the result defensible; the offset being small or
even negative is a legitimate outcome, not a failure.

The exchangeability assumption is the weak point here, and it is why the drift
test exists: train and test span different market regimes, so exchangeability is
questionable and the guarantee may not hold in practice. Measure, do not assume.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- intervals


def conformity_scores(lower: np.ndarray, upper: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """CQR score: how far outside the interval the truth fell (negative = inside).

    max(lower - y, y - upper) is positive when y is outside the interval and
    negative when inside, with magnitude equal to the distance from the nearer
    edge. Taking a high quantile of these scores therefore yields the symmetric
    adjustment that would have contained the desired fraction of the calibration
    set -- including a NEGATIVE adjustment when the interval is already too wide.
    """
    lower, upper, actual = np.asarray(lower), np.asarray(upper), np.asarray(actual)
    return np.maximum(lower - actual, actual - upper)


def conformal_offset(lower: np.ndarray, upper: np.ndarray, actual: np.ndarray,
                     alpha: float = 0.20) -> float:
    """The additive half-width correction for a target coverage of 1 - alpha.

    Uses the finite-sample corrected rank ceil((n+1)(1-alpha))/n rather than the
    plain empirical quantile; that correction is what turns an approximation into
    the actual guarantee.
    """
    scores = conformity_scores(lower, upper, actual)
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration points")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank >= n:            # too few points to reach the level; fall back to max
        return float(np.max(scores))
    return float(np.sort(scores)[rank - 1])


def apply_conformal(lower: np.ndarray, upper: np.ndarray, offset: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Widen (or shrink) an interval by a constant, keeping it ordered."""
    new_lower = np.asarray(lower) - offset
    new_upper = np.asarray(upper) + offset
    # A large negative offset could invert the interval; collapse to the midpoint
    # instead of returning something meaningless.
    crossed = new_lower > new_upper
    if np.any(crossed):
        middle = (new_lower + new_upper) / 2.0
        new_lower = np.where(crossed, middle, new_lower)
        new_upper = np.where(crossed, middle, new_upper)
    return new_lower, new_upper


def coverage(lower: np.ndarray, upper: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean((np.asarray(actual) >= lower) & (np.asarray(actual) <= upper)))


# ---------------------------------------------------------------- direction


def probability_above(quantile_values: np.ndarray, quantile_levels, reference: np.ndarray
                      ) -> np.ndarray:
    """P(target > reference), read off the predictive CDF by interpolation.

    Note this is NOT independent of the median: P(up) > 0.5 exactly when the
    median exceeds the reference, so thresholding it at 0.5 reproduces
    sign(median - reference). Its value is as a RANKING, which is why AUC and a
    calibrated threshold are the metrics that matter.
    """
    quantile_values = np.asarray(quantile_values, dtype="float64")
    levels = np.asarray(quantile_levels, dtype="float64")
    reference = np.asarray(reference, dtype="float64")
    out = np.empty(len(quantile_values))
    for i, row in enumerate(quantile_values):
        out[i] = 1.0 - float(np.interp(reference[i], row, levels, left=0.0, right=1.0))
    return out


def auc_score(probability: np.ndarray, label: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), tie-aware via average ranks."""
    probability, label = np.asarray(probability, dtype="float64"), np.asarray(label)
    positives, negatives = int(label.sum()), int((1 - label).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(probability, kind="mergesort")
    ranks = np.empty(len(probability), dtype="float64")
    ranks[order] = np.arange(1, len(probability) + 1)
    # Average ranks within ties, otherwise a calibrator that maps many inputs to
    # one output would appear to change the ranking when it has not.
    values = probability[order]
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return float((ranks[label == 1].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def brier_score(probability: np.ndarray, label: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability, dtype="float64") - np.asarray(label)) ** 2))


def expected_calibration_error(probability: np.ndarray, label: np.ndarray,
                               bins: int = 10) -> float:
    """Binned |empirical frequency - predicted probability|, weighted by bin size."""
    probability, label = np.asarray(probability, dtype="float64"), np.asarray(label)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probability >= lo) & (probability < hi if i < bins - 1 else probability <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(label[mask].mean() - probability[mask].mean())
    return float(total)


class IsotonicProbabilityCalibrator:
    """Monotone map from raw P(up) to calibrated P(up), fitted on validation.

    Monotone by construction, so the RANKING -- and therefore AUC -- is preserved
    up to tie collapsing. That property is the reason isotonic regression is the
    right tool here: it can fix the location of the decision threshold without
    inventing discrimination the model does not have.
    """

    def __init__(self) -> None:
        self._model = None

    def fit(self, probability: np.ndarray, label: np.ndarray) -> "IsotonicProbabilityCalibrator":
        from sklearn.isotonic import IsotonicRegression
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._model.fit(np.asarray(probability, dtype="float64"), np.asarray(label, dtype="float64"))
        return self

    def transform(self, probability: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("calibrator not fitted")
        return np.asarray(self._model.predict(np.asarray(probability, dtype="float64")))
