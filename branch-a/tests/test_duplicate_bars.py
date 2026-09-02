"""Tests for duplicate-session resolution, including drift against Branch B.

app/duplicate_bars.py is a VENDORED copy of branch-b's resolve_duplicate_bars
(the Docker image cannot see branch-b at runtime). test_matches_branch_b is what
stops the copy drifting: it runs both implementations on the same input and
requires identical output. It skips when branch-b is not on disk, so it passes
inside the container and bites on a development machine.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.duplicate_bars import resolve_duplicate_bars

BRANCH_B = Path(__file__).resolve().parents[2] / "branch-b"


def session(day: str, base: float, bars: int = 5) -> pd.DataFrame:
    """One synthetic trading session of `bars` minutes starting at `base`."""
    stamps = pd.date_range(f"{day} 09:15", periods=bars, freq="1min")
    closes = base + np.arange(bars, dtype=float) * 0.5
    return pd.DataFrame({
        "timestamp": stamps,
        "open": closes - 0.25,
        "high": closes + 0.5,
        "low": closes - 0.5,
        "close": closes,
        "volume": np.full(bars, 1000.0),
    })


def corpus_with_duplicate(adjusted_first: bool) -> pd.DataFrame:
    """Three sessions where the middle one was ingested twice.

    The continuous copy sits near 101 (joining 100 and 102); the unadjusted copy
    sits near 201. `adjusted_first` controls which copy appears first, so a
    keep-first rule gets it right in one ordering and wrong in the other.
    """
    before = session("2025-01-01", 100.0)
    after = session("2025-01-03", 102.0)
    continuous = session("2025-01-02", 101.0)
    unadjusted = session("2025-01-02", 201.0)
    middle = ([continuous, unadjusted] if adjusted_first else [unadjusted, continuous])
    return pd.concat([before, *middle, after], ignore_index=True)


def test_keeps_the_continuous_copy_regardless_of_order():
    """The whole point: the right copy is chosen on continuity, not position."""
    for adjusted_first in (True, False):
        frame = corpus_with_duplicate(adjusted_first)
        resolved, report = resolve_duplicate_bars(frame)

        assert not resolved["timestamp"].duplicated().any()
        assert report["duplicate_sessions"] == 1
        assert report["rows_dropped"] == 5
        assert report["resolved_by"] == {"continuity": 1}

        kept = resolved[resolved["timestamp"].dt.normalize() == pd.Timestamp("2025-01-02")]
        assert kept["close"].max() < 150.0, (
            f"kept the unadjusted copy when adjusted_first={adjusted_first}")


def test_keep_first_would_get_it_wrong():
    """Guards the reason this module exists rather than a one-line dropna."""
    frame = corpus_with_duplicate(adjusted_first=False)
    naive = frame.drop_duplicates(subset="timestamp", keep="first")
    naive_middle = naive[naive["timestamp"].dt.normalize() == pd.Timestamp("2025-01-02")]
    assert naive_middle["close"].max() > 150.0, "fixture no longer exercises the bug"


def test_no_duplicates_is_a_passthrough():
    frame = pd.concat([session("2025-01-01", 100.0), session("2025-01-02", 101.0)],
                      ignore_index=True)
    resolved, report = resolve_duplicate_bars(frame)
    assert report["duplicate_sessions"] == 0
    assert len(resolved) == len(frame)


def test_empty_frame():
    resolved, report = resolve_duplicate_bars(pd.DataFrame())
    assert resolved.empty
    assert report["duplicate_sessions"] == 0


def test_unjudgeable_session_falls_back_to_bar_count():
    """A duplicated day with no neighbour cannot be scored on continuity."""
    long_copy = session("2025-01-02", 101.0, bars=5)
    short_copy = session("2025-01-02", 201.0, bars=5).iloc[:3]
    frame = pd.concat([long_copy, short_copy], ignore_index=True)
    resolved, report = resolve_duplicate_bars(frame)
    assert report["resolved_by"] == {"bar-count": 1}
    assert not resolved["timestamp"].duplicated().any()


@pytest.mark.skipif(not BRANCH_B.exists(), reason="branch-b not present (e.g. in container)")
def test_matches_branch_b():
    """The vendored copy must agree with branch-b's original, row for row.

    branch_b.data imports pytorch_forecasting at module scope; the function
    under test is pure pandas, so the heavy dependencies are stubbed exactly as
    branch-b's own test suite does.
    """
    sys.path.insert(0, str(BRANCH_B))
    for name in ("pytorch_forecasting", "pytorch_forecasting.data", "torch",
                 "lightning", "lightning.pytorch", "sklearn", "sklearn.preprocessing"):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__spec__ = None
            for attribute in ("TimeSeriesDataSet", "GroupNormalizer", "NaNLabelEncoder",
                              "TemporalFusionTransformer"):
                setattr(stub, attribute, type(attribute, (), {}))
            sys.modules[name] = stub
    try:
        from branch_b.data import resolve_duplicate_bars as branch_b_resolve
    except ImportError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"branch_b import unavailable: {exc}")

    for adjusted_first in (True, False):
        frame = corpus_with_duplicate(adjusted_first)
        ours, our_report = resolve_duplicate_bars(frame)

        # branch-b's schema: `date` plus an explicit company column.
        theirs_input = frame.rename(columns={"timestamp": "date"}).assign(company_id="_single")
        theirs, their_report = branch_b_resolve(theirs_input)
        theirs = (theirs.rename(columns={"date": "timestamp"})
                  .drop(columns=["company_id"]).reset_index(drop=True))

        pd.testing.assert_frame_equal(
            ours[["timestamp", "open", "high", "low", "close", "volume"]],
            theirs[["timestamp", "open", "high", "low", "close", "volume"]],
            check_dtype=False,
            obj=f"adjusted_first={adjusted_first}")
        assert our_report["duplicate_sessions"] == their_report["duplicate_sessions"]
        assert our_report["rows_dropped"] == their_report["rows_dropped"]
        assert our_report["resolved_by"] == their_report["resolved_by"]
