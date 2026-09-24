"""Direction metrics. A metric that cannot be computed is None with a reason, never 0.0."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def auc_or_none(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def daily_aucs(y: np.ndarray, p: np.ndarray, mask: np.ndarray, min_stocks: int = 20) -> list[float]:
    """AUC among each date's stocks, for dates with at least `min_stocks` of them.

    Pooled AUC mixes two skills: calling the whole market's direction, and
    ranking stocks against each other on the same day. The mean of these
    isolates the second, which is the one relations between stocks should help.
    """
    out = []
    for yd, pd_, md in zip(y, p, mask):
        if md.sum() >= min_stocks:
            a = auc_or_none(yd[md], pd_[md])
            if a is not None:
                out.append(a)
    return out


def direction_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """AUC (threshold-free) plus TRNet's accuracy / F-score / MCC at `threshold`.

    MCC and AUC are the honest ones: accuracy rewards always guessing the
    majority direction, which in a rising market is most days.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    out: dict = {"n": int(len(y))}
    if len(y) == 0:
        out["not_computed"] = "no labelled samples"
        return out
    pred = (p >= threshold).astype(float)
    up_rate = float(y.mean())
    out.update({
        "up_rate": up_rate,
        "majority_accuracy": max(up_rate, 1 - up_rate),
        "predicted_up_rate": float(pred.mean()),
        "auc": auc_or_none(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else None,
    })
    if out["auc"] is None:
        out["auc_not_computed"] = "only one class present"
    if out["mcc"] is None:
        out["mcc_not_computed"] = "model predicted a single class at this threshold"
    return out
