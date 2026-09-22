"""Chronological split assignment, purged and embargoed.

Deliberately free of heavy imports. This lived in tfrecord_builder.py, which
pulls in mysql.connector and tensorflow at module scope -- so the one piece of
pure arithmetic that decides whether an experiment is trustworthy could not be
imported, and therefore was never tested, while every model trained on a leaking
split. Keeping it here means the guarantee is checkable in isolation.
"""

from __future__ import annotations


def split_for_index(index: int, total: int) -> str:
    """Plain ratio cut. DEPRECATED -- leaks across split boundaries.

    Kept only for reading shards built before the fix. Stride-1 windows put
    near-identical examples either side of the cut, and a window's label bar
    reaches `window_size + horizon` indices past its own start, so the last
    windows of each split are labelled from the next split's bars. Use
    purged_split() for anything new.
    """
    ratio = index / total
    return "train" if ratio < 0.70 else "validation" if ratio < 0.85 else "test"

TRAIN_END = 0.70
VALIDATION_END = 0.85


def purged_split(index: int, total: int, window_size: int, horizon: int,
                 embargo_fraction: float = 0.01) -> str | None:
    """Chronological split with purging and an embargo. None means DROP.

    The problem this fixes, concretely. Windows are built with stride 1, so
    window i and window i+1 share 59 of 60 bars. A plain chronological cut at
    70% therefore puts near-identical windows on both sides of the boundary.
    Worse, window i is labelled from bar i + window_size - 1 + horizon, so the
    last (window_size + horizon) training windows are labelled using bars that
    belong to validation. The model is scored on data it partly trained on, and
    every metric is optimistic by an unknown amount.

    Purging drops any window whose INPUT BARS OR LABEL BAR reach past its
    split's boundary. The embargo drops a further buffer, because volatility
    clusters -- bars either side of a cut are correlated even when they do not
    literally overlap, so adjacency alone leaks information.

    Cost: roughly 2 x (window_size + horizon + embargo) windows per boundary,
    about 250 of 37,000 at 15m. Under 1% of the data to make the remainder
    trustworthy.

    Reference: Lopez de Prado, Advances in Financial Machine Learning, ch. 7.
    """
    train_end = int(total * TRAIN_END)
    validation_end = int(total * VALIDATION_END)
    embargo = max(1, int(total * embargo_fraction))
    # A window's information reaches this many indices beyond its own start.
    reach = window_size + horizon

    if index < train_end:
        # Purge training windows whose label bar lands in validation.
        return None if index + reach > train_end else "train"
    if index < validation_end:
        # Embargo immediately after the boundary, then purge at the far end.
        if index < train_end + embargo:
            return None
        return None if index + reach > validation_end else "validation"
    if index < validation_end + embargo:
        return None
    return "test"
