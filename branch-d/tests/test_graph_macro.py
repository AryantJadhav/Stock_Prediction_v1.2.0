"""Macro nodes in the graph: their own threshold, the same leak rule, hard links."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from branch_d.graph import build_adjacency  # noqa: E402

CRUDE = "macro:CRUDEOIL"


def make_frame(n_days: int = 600, late_only: bool = False, seed: int = 1,
               beta: float = 0.32) -> pd.DataFrame:
    """Stock aaa carries a crude component (corr ~0.2 at the default beta); bbb
    and ccc do not. With late_only, the component exists only in the second half.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    crude_ret = rng.normal(0, 0.02, n_days)
    exposure = np.full(n_days, beta)
    if late_only:
        exposure[: n_days // 2] = 0.0
    rows = []
    for stock, sector in [("aaa", "Paints"), ("bbb", "Bank"), ("ccc", "Pharma")]:
        ret = rng.normal(0, 0.02, n_days) + (exposure * crude_ret if stock == "aaa" else 0.0)
        rows.append(pd.DataFrame({"company_id": stock, "date": dates,
                                  "close": 100 * np.exp(np.cumsum(ret)),
                                  "sector": sector, "industry": sector,
                                  "sub_industry": "Unknown"}))
    rows.append(pd.DataFrame({"company_id": CRUDE, "date": dates,
                              "close": 70 * np.exp(np.cumsum(crude_ret)),
                              "sector": "Unknown", "industry": "Unknown",
                              "sub_industry": "Unknown"}))
    return pd.concat(rows, ignore_index=True)


def dates_of(frame):
    return pd.DatetimeIndex(sorted(frame.date.unique()))


def edge(g, a, b):
    i = {s: n for n, s in enumerate(g.stocks)}
    return g.adjacency[i[a], i[b]]


def test_weak_macro_link_needs_its_own_threshold():
    frame = make_frame()
    d = dates_of(frame)
    strict = build_adjacency(frame, d, macro_ids=(CRUDE,), min_overlap=100)
    loose = build_adjacency(frame, d, macro_ids=(CRUDE,), min_overlap=100,
                            macro_correlation_threshold=0.15)
    assert edge(strict, CRUDE, "aaa") == 0, "0.5 cutoff should miss a ~0.3 macro correlation"
    assert edge(loose, CRUDE, "aaa") > 0, "macro threshold 0.15 should catch it"
    assert edge(loose, CRUDE, "bbb") == 0 and edge(loose, CRUDE, "ccc") == 0
    assert loose.n_macro_correlation_edges == 1


def test_macro_threshold_does_not_loosen_stock_stock_pairs():
    frame = make_frame()
    g = build_adjacency(frame, dates_of(frame), macro_ids=(CRUDE,), min_overlap=100,
                        macro_correlation_threshold=0.0)
    assert edge(g, "aaa", "bbb") == 0, "a stock-stock pair was cut at the macro threshold"


def test_macro_correlation_cannot_see_past_training():
    # Late-half correlation ~0.45, whole-corpus ~0.24; the first half is pure
    # noise with standard error ~0.045, so 0.15 separates them by >3 SE.
    frame = make_frame(n_days=1000, late_only=True, beta=0.5)
    d = dates_of(frame)
    honest = build_adjacency(frame, d[: len(d) // 2], macro_ids=(CRUDE,),
                             min_overlap=100, macro_correlation_threshold=0.15)
    leaky = build_adjacency(frame, d, macro_ids=(CRUDE,), min_overlap=100,
                            macro_correlation_threshold=0.15)
    assert edge(honest, CRUDE, "aaa") == 0, "crude link that only exists later leaked into the graph"
    assert edge(leaky, CRUDE, "aaa") > 0, "fixture broken: the late link should be visible on all dates"


def test_macro_node_gets_no_metadata_edges():
    """Crude's 'Unknown' sector must not join it to unlabelled stocks."""
    frame = make_frame()
    frame.loc[frame.company_id == "bbb", ["sector", "industry"]] = "Unknown"
    g = build_adjacency(frame, dates_of(frame), macro_ids=(CRUDE,), min_overlap=100)
    assert edge(g, CRUDE, "bbb") == 0


def test_hard_links_are_symmetric_deduplicated_and_weighted():
    frame = make_frame()
    g = build_adjacency(frame, dates_of(frame), macro_ids=(CRUDE,), min_overlap=100,
                        hard_links={CRUDE: ["bbb", "bbb", "ccc"]}, hard_link_weight=0.4)
    assert edge(g, CRUDE, "bbb") == pytest.approx(0.4), "duplicate target was double-counted"
    assert edge(g, "bbb", CRUDE) == pytest.approx(0.4)
    assert edge(g, CRUDE, "ccc") == pytest.approx(0.4)
    assert g.n_hard_link_edges == 2
    a = g.adjacency
    assert (a != a.T).nnz == 0


def test_unknown_hard_link_target_raises():
    frame = make_frame()
    with pytest.raises(ValueError, match="zzz"):
        build_adjacency(frame, dates_of(frame), macro_ids=(CRUDE,),
                        hard_links={CRUDE: ["zzz"]})


def test_macro_id_missing_from_frame_raises():
    frame = make_frame()
    with pytest.raises(ValueError, match="GOLD"):
        build_adjacency(frame, dates_of(frame), macro_ids=(CRUDE, "macro:GOLD"))
