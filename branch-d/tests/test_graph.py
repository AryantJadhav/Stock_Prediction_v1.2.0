"""Tests for the cross-stock graph, weighted toward the one failure that matters.

The GCN will happily train on a leaky adjacency and report excellent numbers, so
these tests exist mainly to prove that correlation edges cannot see past the last
training date.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from branch_d.graph import (  # noqa: E402
    GraphLeakError, build_adjacency, normalise,
)


def make_frame(n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Four stocks. A and B co-move only in the SECOND half of the corpus."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    half = n_days // 2

    shared_late = rng.normal(0, 0.02, n_days)
    shared_late[:half] = 0.0  # no shared component before the midpoint

    rows = []
    for stock, sector, uses_late in [
        ("aaa", "Bank", True), ("bbb", "Bank", True),
        ("ccc", "Pharma", False), ("ddd", "Pharma", False),
    ]:
        noise = rng.normal(0, 0.02, n_days)
        ret = noise + (shared_late if uses_late else 0.0)
        close = 100.0 * np.exp(np.cumsum(ret))
        rows.append(pd.DataFrame({
            "company_id": stock, "date": dates, "close": close,
            "sector": sector, "industry": sector, "sub_industry": sector,
        }))
    return pd.concat(rows, ignore_index=True)


def test_correlation_edges_cannot_see_past_training():
    """A and B correlate only after the midpoint.

    Fitted on the FIRST half, the graph must not know that -- so A-B should
    carry metadata weight only. Fitted on everything, it should pick the
    correlation up. If both give the same answer, the split is not being
    honoured and every downstream number is suspect.
    """
    frame = make_frame()
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    first_half, everything = dates[: len(dates) // 2], dates

    honest = build_adjacency(frame, first_half, correlation_threshold=0.3,
                             min_overlap=50)
    leaky = build_adjacency(frame, everything, correlation_threshold=0.3,
                            min_overlap=50)

    assert honest.n_correlation_edges == 0, (
        "graph fitted on the first half found a correlation that only exists "
        "in the second half -- lookahead")
    assert leaky.n_correlation_edges > 0, (
        "fixture is broken: the late correlation should be visible when the "
        "whole corpus is used")


def test_empty_train_dates_raises():
    with pytest.raises(GraphLeakError):
        build_adjacency(make_frame(), pd.DatetimeIndex([]))


def test_train_dates_outside_corpus_raises():
    frame = make_frame()
    with pytest.raises(GraphLeakError):
        build_adjacency(frame, pd.DatetimeIndex(["2099-01-01"]))


def test_same_sector_stocks_are_connected():
    frame = make_frame()
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    g = build_adjacency(frame, dates[:200])
    i = {s: n for n, s in enumerate(g.stocks)}
    assert g.adjacency[i["aaa"], i["bbb"]] > 0, "same-sector pair unconnected"
    assert g.adjacency[i["aaa"], i["ccc"]] == 0, "cross-sector pair connected"


def test_adjacency_is_symmetric_with_zero_diagonal():
    frame = make_frame()
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    a = build_adjacency(frame, dates[:200]).adjacency
    assert (a != a.T).nnz == 0, "adjacency is not symmetric"
    assert np.allclose(a.diagonal(), 0.0), "self-loops belong in normalise()"


def test_normalise_matches_kipf_welling():
    """D^-1/2 (A + I) D^-1/2, checked against a hand-computed 2-node case."""
    import scipy.sparse as sp
    a = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    got = normalise(a).toarray()
    # A + I = [[1,1],[1,1]]; degrees are 2 and 2; so every entry is 1/2.
    assert np.allclose(got, np.full((2, 2), 0.5)), got


def test_isolated_node_survives_normalisation():
    """A stock with no neighbours must keep itself, not become NaN or zero."""
    import scipy.sparse as sp
    a = sp.csr_matrix(np.zeros((3, 3)))
    got = normalise(a).toarray()
    assert np.allclose(got, np.eye(3)), got
    assert np.isfinite(got).all()


def test_unknown_label_does_not_create_edges():
    """The defect that made the real graph 95.6% complete.

    sub_industry is 97.5% "Unknown" in the production corpus. If that counts as
    a shared attribute, 516 stocks form one clique and the GCN degenerates into
    a market average.
    """
    frame = make_frame()
    frame["sub_industry"] = "Unknown"          # as in the real data
    frame.loc[frame.company_id == "aaa", "sector"] = "Unknown"
    frame.loc[frame.company_id == "ccc", "sector"] = "Unknown"
    frame["industry"] = frame["sector"]
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))

    g = build_adjacency(frame, dates[:200], correlation_threshold=2.0)
    i = {s: n for n, s in enumerate(g.stocks)}
    # aaa and ccc share only the value "Unknown", and are in different real
    # sectors. They must not be connected.
    assert g.adjacency[i["aaa"], i["ccc"]] == 0, (
        "two unlabelled stocks were joined -- 'Unknown' is being treated as a "
        "shared attribute")
    # bbb and ddd keep their real sectors and are still different, so also apart.
    assert g.adjacency[i["bbb"], i["ddd"]] == 0
