"""Walk-forward folds on the trading calendar, with an embargo between segments.

Each fold is expanding-window: train runs from the first usable date up to the
validation block, validation is the `val_months` before the test block, and
the last `embargo_days` trading days of train and of validation are dropped.
A sample on date t is labelled with the close of t+1, so without the embargo
the final training labels would be read off validation dates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from branch_d.config import SplitConfig


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray    # positions into the calendar
    val: np.ndarray
    test: np.ndarray


def candidate_positions(n_dates: int, lag: int) -> np.ndarray:
    """Dates with a full `lag`-return window behind them and a next-day label."""
    # Returns start at position 1, so a full window ends no earlier than `lag`.
    return np.arange(lag, n_dates - 1)


def _block(calendar: pd.DatetimeIndex, pos: np.ndarray, lo, hi_exclusive) -> np.ndarray:
    dates = calendar[pos]
    return pos[(dates >= lo) & (dates < hi_exclusive)]


def make_folds(calendar: pd.DatetimeIndex, lag: int, cfg: SplitConfig) -> list[Fold]:
    pos = candidate_positions(len(calendar), lag)
    folds = []
    for k, (start, end) in enumerate(cfg.test_blocks, 1):
        test_start = pd.Timestamp(start)
        test = _block(calendar, pos, test_start, pd.Timestamp(end) + pd.Timedelta(days=1))
        val_start = test_start - pd.DateOffset(months=cfg.val_months)
        val = _block(calendar, pos, val_start, test_start)
        train = _block(calendar, pos, calendar[0], val_start)
        if cfg.embargo_days:
            val, train = val[: -cfg.embargo_days], train[: -cfg.embargo_days]
        fold = Fold(name=f"fold{k}", train=train, val=val, test=test)
        validate_fold(fold, cfg.embargo_days)
        folds.append(fold)
    return folds


def final_fold(calendar: pd.DatetimeIndex, lag: int, cfg: SplitConfig) -> Fold:
    """Train/val split ending at the last usable date, for the deployable model."""
    pos = candidate_positions(len(calendar), lag)
    val_start = calendar[pos[-1]] - pd.DateOffset(months=cfg.val_months)
    val = pos[calendar[pos] >= val_start]
    train = pos[calendar[pos] < val_start]
    if cfg.embargo_days:
        train = train[: -cfg.embargo_days]
    fold = Fold(name="final", train=train, val=val, test=np.array([], dtype=int))
    validate_fold(fold, cfg.embargo_days)
    return fold


def validate_fold(fold: Fold, embargo_days: int) -> None:
    for name in ("train", "val"):
        if len(getattr(fold, name)) == 0:
            raise ValueError(f"{fold.name}: {name} segment is empty")
    segments = [s for s in (fold.train, fold.val, fold.test) if len(s)]
    for earlier, later in zip(segments, segments[1:]):
        gap = later.min() - earlier.max()
        if gap <= embargo_days:
            raise ValueError(f"{fold.name}: segments only {gap} trading days apart, "
                             f"embargo is {embargo_days}")
