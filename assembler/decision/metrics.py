"""Ranking and trading metrics, per decision date."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MIN_STOCKS = 20


def daily_ic(score, fwd, dates) -> np.ndarray:
    """Spearman correlation between score and forward return, one value per date."""
    df = pd.DataFrame({"d": dates, "s": score, "f": fwd}).dropna()
    df = df[df.groupby("d")["s"].transform("size") >= MIN_STOCKS]
    r = df.groupby("d")[["s", "f"]].rank()
    r["d"] = df["d"]
    return r.groupby("d").apply(lambda g: g["s"].corr(g["f"]), include_groups=False).to_numpy()


def summary(ic: np.ndarray, horizon: int) -> dict:
    ic = ic[np.isfinite(ic)]
    if len(ic) < 3:
        return {"ic": float("nan"), "t": float("nan"), "pct_positive": float("nan"), "dates": int(len(ic))}
    t = ic.mean() / (ic.std(ddof=1) / math.sqrt(len(ic)))
    return {"ic": float(ic.mean()), "t_overlap_adjusted": float(t / math.sqrt(horizon)),
            "pct_positive": float((ic > 0).mean()), "dates": int(len(ic))}


def decile_spread(score, fwd, dates, cost_round_trip: float) -> dict:
    """Mean forward return of the top 10 % minus the bottom 10 %, and of the top 10 % net of costs."""
    df = pd.DataFrame({"d": dates, "s": score, "f": fwd}).dropna()
    df = df[df.groupby("d")["s"].transform("size") >= MIN_STOCKS]
    q = df.groupby("d")["s"].rank(pct=True)
    top = df[q > 0.9].groupby("d")["f"].mean()
    bot = df[q <= 0.1].groupby("d")["f"].mean()
    return {"top_minus_bottom": float((top - bot).mean()), "top_net_of_costs": float(top.mean() - cost_round_trip),
            "top_gross": float(top.mean())}
