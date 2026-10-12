"""Crash-detection metrics, scored per EVENT: one stock on one reaction day.

A stock can file several announcements that map to the same reaction day; they share one
outcome, so they are scored as one event with the HIGHEST score among them. Counting each
filing separately would let one crash be "caught" several times.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_events(score: np.ndarray, y: np.ndarray, groups) -> tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"g": groups, "s": score, "y": y})
    ev = df.groupby("g", sort=False).agg(s=("s", "max"), y=("y", "max"))
    return ev["s"].to_numpy(), ev["y"].to_numpy()


def _ap(s: np.ndarray, y: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    precision = tp / np.arange(1, len(yy) + 1)
    return float((precision * yy).sum() / yy.sum())


def average_precision(score, y, groups=None) -> float:
    """Area under the precision-recall curve (higher = crashes ranked above the rest)."""
    if groups is not None:
        score, y = to_events(np.asarray(score), np.asarray(y), groups)
    return _ap(np.asarray(score, float), np.asarray(y, int))


def threshold_at_false_alarm_rate(score, y, groups, rate: float) -> float:
    """Score above which `rate` of the NON-crash events are flagged (set on validation)."""
    s, yy = to_events(np.asarray(score), np.asarray(y), groups)
    return float(np.quantile(s[yy == 0], 1 - rate))


def recall_and_far(score, y, groups, threshold: float) -> dict:
    s, yy = to_events(np.asarray(score), np.asarray(y), groups)
    flag = s > threshold
    crashes, normal = yy == 1, yy == 0
    return {"recall": float(flag[crashes].mean()) if crashes.any() else float("nan"),
            "false_alarm_rate": float(flag[normal].mean()) if normal.any() else float("nan"),
            "caught": int((flag & crashes).sum()), "missed": int((~flag & crashes).sum()),
            "false_alarms": int((flag & normal).sum()), "events": int(len(yy)), "crashes": int(crashes.sum())}


def bootstrap_ap_ratio(score, y, groups, days, n: int, seed: int = 0) -> tuple[float, float]:
    """95 % interval of AP / base rate, resampling whole reaction days."""
    df = pd.DataFrame({"g": groups, "s": score, "y": y, "d": days})
    ev = df.groupby("g", sort=False).agg(s=("s", "max"), y=("y", "max"), d=("d", "first")).sort_values("d")
    s_all, y_all = ev["s"].to_numpy(float), ev["y"].to_numpy(int)
    bounds = np.r_[0, np.flatnonzero(ev["d"].to_numpy()[1:] != ev["d"].to_numpy()[:-1]) + 1, len(ev)]
    slices = [np.arange(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n):
        idx = np.concatenate([slices[i] for i in rng.integers(0, len(slices), len(slices))])
        base = y_all[idx].mean()
        if base > 0:
            ratios.append(_ap(s_all[idx], y_all[idx]) / base)
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))
