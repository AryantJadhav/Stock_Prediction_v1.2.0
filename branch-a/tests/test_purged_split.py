"""Tests for the purged chronological split.

These assert the PROPERTY that matters -- no window's information reaches into a
later split -- rather than pinning exact boundary indices, so the tests stay
meaningful if the ratios or the embargo fraction are retuned.

The leak these protect against is not hypothetical: every Branch A model trained
before this fix used a plain ratio cut, and 317 of them were reported "usable"
on metrics that were therefore optimistic by an unknown amount.
"""

from __future__ import annotations

import pytest

from app.splits import TRAIN_END, VALIDATION_END, purged_split, split_for_index

TOTAL = 10_000
WINDOW = 60
HORIZON = 15


def assignments(total=TOTAL, window=WINDOW, horizon=HORIZON):
    return [(i, purged_split(i, total, window, horizon)) for i in range(total)]


def test_no_training_window_is_labelled_from_a_later_split():
    """The core guarantee. A window at index i uses bars up to i + window +
    horizon; if that reaches past the train boundary, the label comes from
    validation and the model is scored on data it partly trained on."""
    train_end = int(TOTAL * TRAIN_END)
    reach = WINDOW + HORIZON
    for index, split in assignments():
        if split == "train":
            assert index + reach <= train_end, (
                f"train window {index} reaches index {index + reach}, "
                f"past the train boundary {train_end}")


def test_no_validation_window_reaches_into_test():
    validation_end = int(TOTAL * VALIDATION_END)
    reach = WINDOW + HORIZON
    for index, split in assignments():
        if split == "validation":
            assert index + reach <= validation_end


def test_splits_stay_chronological():
    """train entirely before validation, validation entirely before test."""
    seen = {"train": [], "validation": [], "test": []}
    for index, split in assignments():
        if split is not None:
            seen[split].append(index)
    assert max(seen["train"]) < min(seen["validation"])
    assert max(seen["validation"]) < min(seen["test"])


def test_every_split_is_populated():
    """A purge that empties a split would silently destroy the experiment."""
    counts = {"train": 0, "validation": 0, "test": 0}
    for _index, split in assignments():
        if split is not None:
            counts[split] += 1
    for name, count in counts.items():
        assert count > 0, f"{name} split is empty"


def test_purging_cost_is_bounded_and_dominated_by_the_embargo():
    """Pins the real cost so a retune is a decision, not a surprise.

    At TOTAL=10,000 with window=60, horizon=15, embargo_fraction=0.01:
        purge   2 x (window + horizon - 1) =  148 windows
        embargo 2 x (TOTAL * 0.01)         =  200 windows
                                              348 = 3.5%

    Note the embargo scales with dataset size while the purge does not, so the
    embargo dominates and grows as a FIXED FRACTION. purged_split's docstring
    says "about 250 of 37,000 ... under 1%", which implies an embargo near 50 --
    i.e. a fraction around 0.0014, not the 0.01 the signature defaults to. The
    docstring understates its own cost by roughly 3.5x; the code is the
    authority here, and 3.5% remains a cheap price for trustworthy metrics.
    """
    dropped = sum(1 for _index, split in assignments() if split is None)
    reach = WINDOW + HORIZON
    expected_purge = 2 * (reach - 1)
    expected_embargo = 2 * int(TOTAL * 0.01)
    assert dropped == expected_purge + expected_embargo, (
        f"purged {dropped}, expected {expected_purge} + {expected_embargo}")
    assert dropped / TOTAL < 0.05, f"purged {dropped / TOTAL:.1%} of windows"


def test_there_is_a_gap_between_splits():
    """The embargo. Adjacent bars are correlated even when they do not overlap,
    so touching splits leak information even after purging."""
    last_train = max(i for i, s in assignments() if s == "train")
    first_validation = min(i for i, s in assignments() if s == "validation")
    assert first_validation - last_train > WINDOW + HORIZON


@pytest.mark.parametrize("window,horizon", [(60, 1), (60, 15), (30, 5), (120, 30)])
def test_guarantee_holds_across_configurations(window, horizon):
    train_end = int(TOTAL * TRAIN_END)
    for index in range(TOTAL):
        if purged_split(index, TOTAL, window, horizon) == "train":
            assert index + window + horizon <= train_end


def test_deprecated_splitter_demonstrates_the_leak():
    """Documents why split_for_index was replaced, so the contrast is testable
    rather than only described in a docstring."""
    train_end = int(TOTAL * TRAIN_END)
    reach = WINDOW + HORIZON
    leaking = [i for i in range(TOTAL)
               if split_for_index(i, TOTAL) == "train" and i + reach > train_end]
    assert leaking, "expected the plain ratio cut to leak"
    assert len(leaking) == reach - 1 or len(leaking) >= WINDOW
