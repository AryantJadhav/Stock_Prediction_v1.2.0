"""Branch D v2 relations: direction, training-only fitting, and the size-index exclusion."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from branch_d.data.relations import (RELATIONS, build_relations, heavyweight_matrix,
                                     sectoral_memberships)

CRUDE = "macro:CRUDEOIL"


def _world(n_days=600, late_only=False, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    crude = rng.normal(0, 0.02, n_days)
    shared = rng.normal(0, 0.02, n_days)
    beta = np.full(n_days, 0.6)
    if late_only:
        beta[: n_days // 2] = 0.0
    specs = {  # id: (symbol, industry, sector, return driver)
        "big": ("ONGC", "Oil", "Energy", 0.5 * crude + rng.normal(0, 0.01, n_days)),
        "mid": ("MID", "Oil", "Energy", rng.normal(0, 0.02, n_days)),
        "sml": ("SML", "Oil", "Energy", beta * shared + rng.normal(0, 0.01, n_days)),
        "twin": ("TWIN", "Bank", "Finance", beta * shared + rng.normal(0, 0.01, n_days)),
        "lone": ("LONE", "Unknown", "Unknown", rng.normal(0, 0.02, n_days)),
    }
    rows = [pd.DataFrame({"company_id": c, "date": dates, "close": 100 * np.exp(np.cumsum(r)),
                          "sector": sec, "industry": ind, "sub_industry": "Unknown"})
            for c, (_s, ind, sec, r) in specs.items()]
    rows.append(pd.DataFrame({"company_id": CRUDE, "date": dates, "close": 60 * np.exp(np.cumsum(crude)),
                              "sector": "Unknown", "industry": "Unknown", "sub_industry": "Unknown"}))
    frame = pd.concat(rows, ignore_index=True)
    universe = pd.DataFrame([{"company_id": c, "symbol": s, "sector": sec, "industry": ind}
                             for c, (s, ind, sec, _r) in specs.items()])
    weights = pd.DataFrame({"big": 0.6, "mid": 0.3, "sml": 0.1, "twin": 1.0}, index=dates)
    return frame, universe, weights, dates


def _build(frame, universe, weights, train_dates, **kw):
    membership = pd.DataFrame({"symbol": ["ONGC", "SML", "ONGC", "TWIN", "SML", "TWIN"],
                               "index_id": [25, 25, 1, 1, 200, 200],
                               "index_name": ["NIFTY OIL & GAS", "NIFTY OIL & GAS", "NIFTY 50", "NIFTY 50",
                                              "ADDED LATER", "ADDED LATER"]})
    return build_relations(frame, universe, ["big", "mid", "sml", "twin", "lone"], (CRUDE,),
                           train_dates, weights, membership=membership, min_overlap=100, **kw)


def _a(rs, rel, dst, src):
    i = {c: k for k, c in enumerate(rs.nodes)}
    return rs.matrices[rel][i[dst], i[src]]


def test_heavyweight_edges_point_down_only():
    frame, uni, w, d = _world()
    rs = _build(frame, uni, w, d[:300])
    assert _a(rs, "heavyweight", "sml", "big") == pytest.approx(0.6)
    assert _a(rs, "heavyweight", "mid", "big") == pytest.approx(0.6)
    assert _a(rs, "heavyweight", "sml", "mid") == pytest.approx(0.3)
    assert _a(rs, "heavyweight", "big", "sml") == 0 and _a(rs, "heavyweight", "big", "mid") == 0
    assert rs.matrices["heavyweight"][:, list(rs.nodes).index("sml")].nnz == 0, "a 10% stock is not a heavyweight"


def test_heavyweight_uses_weights_at_train_end_not_later():
    frame, uni, w, d = _world()
    w.loc[d[400]:, "sml"] = 0.9        # sml becomes the giant only after training ends
    rs = _build(frame, uni, w, d[:300])
    assert _a(rs, "heavyweight", "big", "sml") == 0


def test_macro_only_sends():
    frame, uni, w, d = _world()
    rs = _build(frame, uni, w, d)
    col = list(rs.nodes).index(CRUDE)
    assert rs.matrices["macro"][col].nnz == 0, "a stock sent a message to the crude node"
    assert _a(rs, "macro", "big", CRUDE) > 0


def test_correlation_relations_see_training_dates_only():
    frame, uni, w, d = _world(n_days=1000, late_only=True)
    early = _build(frame, uni, w, d[:500], correlation_threshold=0.4)
    full = _build(frame, uni, w, d, correlation_threshold=0.4)
    assert _a(early, "comovement", "sml", "twin") == 0, "co-movement that only exists later leaked in"
    assert _a(full, "comovement", "sml", "twin") > 0, "fixture broken: late co-movement should show on all dates"


def test_sector_index_excludes_size_lists_and_added_ids():
    frame, uni, w, d = _world()
    rs = _build(frame, uni, w, d)
    assert _a(rs, "sector_index", "sml", "big") > 0
    assert _a(rs, "sector_index", "twin", "big") == 0, "NIFTY 50 (a size list) created a link"
    assert _a(rs, "sector_index", "twin", "sml") == 0, "an index id >= 122 created a link"
    kept = sectoral_memberships(pd.DataFrame({"symbol": ["A", "B", "C"], "index_id": [18, 1, 131],
                                              "index_name": ["NIFTY BANK", "NIFTY 50", "COAL LINKED"]}))
    assert list(kept.symbol) == ["A"]


def test_unknown_labels_and_row_normalisation():
    frame, uni, w, d = _world()
    rs = _build(frame, uni, w, d)
    lone = list(rs.nodes).index("lone")
    assert rs.matrices["industry"][lone].nnz == 0 and rs.matrices["sector"][lone].nnz == 0
    for r in RELATIONS:
        if r == "heavyweight":
            continue
        sums = np.asarray(rs.matrices[r].sum(axis=1)).ravel()
        assert np.all(np.isclose(sums, 1.0) | np.isclose(sums, 0.0)), r


def test_heavyweight_matrix_skips_unlabelled_industry():
    idx = {"a": 0, "b": 1}
    a = heavyweight_matrix(pd.Series({"a": 0.9, "b": 0.1}), pd.Series({"a": "Unknown", "b": "Unknown"}), idx, 0.1)
    assert a.nnz == 0


def test_curated_macro_link_is_one_way():
    frame, uni, w, d = _world()
    rs = _build(frame, uni, w, d[:300])
    assert _a(rs, "macro", "big", CRUDE) > 0, "ONGC should carry its curated crude link"
    assert _a(rs, "macro", CRUDE, "big") == 0, "the curated link was made two-way"
