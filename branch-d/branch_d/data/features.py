"""Node features and labels on a dense (date x node) panel.

TRNet feeds each node the window of its last T closing prices, min-max scaled
over the whole series. Under walk-forward that scaling breaks: test prices sit
outside the training range. We feed the same closing-price path as T daily log
returns instead, divided by each node's training-period volatility -- same
information, stationary, and the only fitted quantity (the volatility) is
estimated on training dates only.

Label: 1 if the next session's close is higher, 0 if lower. An unchanged close
is not a direction and is left unlabelled.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_SCALE_OBS = 60


@dataclass(frozen=True)
class Panel:
    dates: pd.DatetimeIndex
    nodes: tuple[str, ...]
    close: np.ndarray        # [D, N], NaN where the node has no bar
    is_macro: np.ndarray     # [N] bool


def build_panel(frame: pd.DataFrame, calendar: pd.DatetimeIndex, nodes: tuple[str, ...],
                macro_ids: tuple[str, ...]) -> Panel:
    wide = (frame[frame["company_id"].isin(nodes)]
            .pivot(index="date", columns="company_id", values="close")
            .reindex(index=calendar, columns=list(nodes)))
    return Panel(dates=calendar, nodes=tuple(nodes), close=wide.to_numpy(dtype="float64"),
                 is_macro=np.isin(list(nodes), list(macro_ids)))


def log_returns(close: np.ndarray) -> np.ndarray:
    out = np.full_like(close, np.nan)
    out[1:] = np.log(close[1:] / close[:-1])
    return out


def fit_scale(returns: np.ndarray, train_positions: np.ndarray) -> np.ndarray:
    """Per-node std of daily log returns on training dates only.

    A node with too little training history (listed late) gets the median of
    the others -- a constant from training data, not a peek at its future.
    """
    train = returns[train_positions]
    counts = np.isfinite(train).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        std = np.nanstd(train, axis=0, ddof=1)
    ok = (counts >= MIN_SCALE_OBS) & np.isfinite(std) & (std > 0)
    if not ok.any():
        raise ValueError("no node has enough training history to fit a return scale")
    return np.where(ok, std, np.median(std[ok]))


def standardise(returns: np.ndarray, scale: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(returns / scale, -clip, clip)


def direction_labels(close: np.ndarray) -> np.ndarray:
    y = np.full_like(close, np.nan)
    nxt, cur = close[1:], close[:-1]
    y[:-1] = np.where(nxt > cur, 1.0, np.where(nxt < cur, 0.0, np.nan))
    return y
