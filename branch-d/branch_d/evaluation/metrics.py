"""Direction metrics. A metric that cannot be computed is None with a reason, never 0.0."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def xs_auc_per_bar(score: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                   min_stocks: int = 20) -> torch.Tensor:
    """AUC across stocks within each bar (Mann-Whitney), NaN where not computable.

    score, y, mask: [bars, stocks]; y is 0/1, mask marks scored entries.
    """
    s = score.float().masked_fill(~mask, float("-inf"))
    ranks = s.argsort(dim=1).argsort(dim=1).double() + 1
    ranks = ranks - (~mask).sum(1, keepdim=True).double()
    pos = (y > 0.5) & mask
    n1 = pos.sum(1).double()
    n0 = mask.sum(1).double() - n1
    auc = ((ranks * pos).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    bad = (mask.sum(1) < min_stocks) | (n1 == 0) | (n0 == 0)
    return auc.masked_fill(bad, float("nan"))


def decile_spread(score: np.ndarray, next_ab: np.ndarray, mask: np.ndarray,
                  q: float = 0.1, min_stocks: int = 20) -> np.ndarray:
    """Per bar: mean next-bar abnormal return of the top `q` by score minus the bottom `q`."""
    out = np.full(len(score), np.nan)
    for i in range(len(score)):
        m = mask[i] & np.isfinite(next_ab[i])
        if m.sum() < min_stocks:
            continue
        s, r = score[i, m], next_ab[i, m]
        k = max(1, int(len(s) * q))
        order = np.argsort(s)
        out[i] = r[order[-k:]].mean() - r[order[:k]].mean()
    return out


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
