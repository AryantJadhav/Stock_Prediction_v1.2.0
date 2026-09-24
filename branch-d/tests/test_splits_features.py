"""Walk-forward splits and features must never read past the date they stand on."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from branch_d.config import SplitConfig
from branch_d.data.features import Panel, direction_labels, fit_scale, log_returns
from branch_d.data.splits import Fold, final_fold, make_folds, validate_fold
from branch_d.training.dataset import build_tensors

CAL = pd.bdate_range("2021-01-01", "2024-12-31")
SPLITS = SplitConfig(test_blocks=[("2023-01-01", "2023-06-30"), ("2023-07-01", "2023-12-31")],
                     val_months=6, embargo_days=5)


def test_folds_are_ordered_and_embargoed():
    for f in make_folds(CAL, lag=15, cfg=SPLITS):
        assert f.train.max() + 5 < f.val.min()
        assert f.val.max() + 5 < f.test.min()
        # the last training label is the close of train.max()+1, which must precede validation
        assert f.train.max() + 1 < f.val.min()
        assert CAL[f.test.min()] >= pd.Timestamp("2023-01-01")


def test_final_fold_ends_at_last_labelled_date():
    f = final_fold(CAL, lag=15, cfg=SPLITS)
    assert f.val.max() == len(CAL) - 2          # the last date has no next-day label
    assert len(f.test) == 0


def test_overlapping_segments_are_rejected():
    bad = Fold("bad", train=np.arange(0, 100), val=np.arange(103, 150), test=np.array([], int))
    with pytest.raises(ValueError, match="embargo"):
        validate_fold(bad, embargo_days=5)


def test_return_scale_is_fitted_on_training_dates_only():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 2)), axis=0))
    train = np.arange(1, 200)
    before = fit_scale(log_returns(close), train)
    close[250:] *= np.exp(np.cumsum(rng.normal(0, 0.2, (150, 2)), axis=0))   # wild future
    after = fit_scale(log_returns(close), train)
    np.testing.assert_allclose(before, after)


def test_late_listing_gets_a_training_constant_scale():
    r = np.full((300, 3), np.nan)
    rng = np.random.default_rng(1)
    r[:, 0] = rng.normal(0, 0.01, 300)
    r[:, 1] = rng.normal(0, 0.03, 300)
    r[250:, 2] = rng.normal(0, 0.5, 50)          # lists after training ends
    s = fit_scale(r, np.arange(0, 200))
    assert s[2] == pytest.approx(np.median(s[:2]))


def test_unchanged_close_is_not_a_direction():
    close = np.array([[10.0], [11.0], [11.0], [9.0]])
    y = direction_labels(close)
    assert y[0, 0] == 1 and np.isnan(y[1, 0]) and y[2, 0] == 0 and np.isnan(y[3, 0])


def _panel(close, macro=None):
    n = close.shape[1]
    return Panel(dates=pd.bdate_range("2022-01-03", periods=len(close)),
                 nodes=tuple(f"n{i}" for i in range(n)), close=close,
                 is_macro=np.array([i == macro for i in range(n)]))


TRAIN = np.arange(5, 120)     # at least MIN_SCALE_OBS returns per node


def test_window_at_t_does_not_see_t_plus_one():
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (200, 3)), axis=0))
    t = 150
    a = build_tensors(_panel(close.copy()), lag=5, clip=5.0, train_positions=TRAIN)
    changed = close.copy()
    changed[t + 1:] *= 3.0
    b = build_tensors(_panel(changed), lag=5, clip=5.0, train_positions=TRAIN)
    assert np.array_equal(a.x[t].numpy(), b.x[t].numpy())


def test_macro_nodes_are_inputs_never_targets():
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (200, 3)), axis=0))
    t = build_tensors(_panel(close, macro=2), lag=5, clip=5.0, train_positions=TRAIN)
    assert not t.mask[:, 2].any()
    assert t.x[30, 2].abs().sum() > 0


def test_incomplete_window_is_zeroed_and_masked():
    rng = np.random.default_rng(4)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (200, 2)), axis=0))
    close[:30, 1] = np.nan                        # lists on day 30
    t = build_tensors(_panel(close), lag=5, clip=5.0, train_positions=TRAIN)
    assert not t.mask[33, 1] and t.x[33, 1].abs().sum() == 0
    assert t.mask[36, 1]
