"""Branch D v2: relational model wiring, bar tensors (no look-ahead), metric and gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from branch_d.evaluation.gate_v2 import evaluate_gate_v2
from branch_d.evaluation.metrics import decile_spread, xs_auc_per_bar
from branch_d.model_v2 import RelationalGCN
from branch_d.training.bar_dataset import build_bar_tensors, make_batch


def _poke(model, node, n=3, f=4):
    torch.manual_seed(0)
    x = torch.randn(1, n, f)
    base = model(x)
    x2 = x.clone()
    x2[0, node] += 3.0
    return (model(x2) - base).abs()[0].detach()


def _open(model):
    with torch.no_grad():
        for lin in model.self_lin:
            lin.bias.fill_(5.0)   # keep ReLUs open so reach is structural


def test_no_relations_means_every_node_stands_alone():
    m = RelationalGCN(4, None)
    d = _poke(m, 0)
    assert d[0] > 0 and torch.all(d[1:] == 0)


def test_directed_edge_carries_one_way_only():
    a = np.zeros((3, 3))
    a[1, 0] = 1.0                            # node 0 sends to node 1
    m = RelationalGCN(4, {"heavyweight": a})
    _open(m)
    assert _poke(m, 0)[1] > 0, "receiver did not hear the sender"
    assert _poke(m, 1)[0] == 0, "message flowed backwards up a directed edge"


def test_relation_mask_silences_a_relation_and_gates_are_trainable():
    a = np.zeros((3, 3))
    a[1, 0] = 1.0
    m = RelationalGCN(4, {"heavyweight": a})
    _open(m)
    m.relation_mask[0] = 0.0
    assert _poke(m, 0)[1] == 0
    assert all(g.requires_grad for g in m.gate)
    assert set(m.relation_gates()) == {"heavyweight"}
    assert "adj" not in m.state_dict()


def _bars(n_days=90, per_day=5, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9 + k) for d in days for k in range(per_day)])
    ab = pd.DataFrame(rng.normal(0, 0.01, (len(idx), 2)), index=idx, columns=["a", "b"])
    first = np.r_[True, idx.normalize()[1:] != idx.normalize()[:-1]]
    ab.iloc[first] = np.nan                                   # no overnight returns
    vol = pd.DataFrame(rng.uniform(1, 2, (len(idx), 2)), index=idx, columns=["a", "b"])
    macro = pd.DataFrame({"macro:X": 60 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))}, index=days)
    weights = pd.DataFrame({"a": 0.7, "b": 0.3}, index=days)
    return ab, vol, idx.normalize(), days, macro, weights


def _tensors(ab, vol, day, days, macro, weights, lag=3):
    nodes = ("a", "b", "macro:X")
    is_macro = np.array([False, False, True])
    train = np.arange(lag, len(ab) // 2)
    return build_bar_tensors(ab, vol, day, nodes, is_macro, macro, weights, days, train, lag=lag,
                             rel_volume_window=4)


def test_label_is_next_bar_in_same_session_and_last_bar_is_unlabelled():
    ab, vol, day, days, macro, w = _bars()
    t = _tensors(ab, vol, day, days, macro, w)
    k = 12                                                     # a mid-session bar
    assert t.y[k, 0].item() == int(ab.iloc[k + 1, 0] > 0)
    last_of_day = 4                                            # bar 4 is the session's last
    assert t.y[last_of_day, 0].item() == -1, "a label crossed the overnight gap"


def test_window_at_t_does_not_see_t_plus_one():
    ab, vol, day, days, macro, w = _bars()
    k = 300          # after the training bars, so the fitted scale is not what changes
    a = _tensors(ab, vol, day, days, macro, w)
    ab2 = ab.copy()
    ab2.iloc[k + 1:] *= 50
    b = _tensors(ab2, vol, day, days, macro, w)
    xa, _, _ = make_batch(a, torch.tensor([k]))
    xb, _, _ = make_batch(b, torch.tensor([k]))
    assert torch.equal(xa, xb)


def test_macro_is_input_never_target_and_uses_prior_days_only():
    ab, vol, day, days, macro, w = _bars()
    t = _tensors(ab, vol, day, days, macro, w)
    x, _, scored = make_batch(t, torch.arange(20, 60))
    assert not scored[:, 2].any()
    k = 300          # a test-period bar: training days end well before it
    today = day[k]
    later = macro.copy()
    later.loc[later.index > today] *= 3                        # future macro must not matter
    t2 = _tensors(ab, vol, day, days, later, w)
    assert torch.equal(make_batch(t, torch.tensor([k]))[0], make_batch(t2, torch.tensor([k]))[0])


def test_xs_auc_matches_sklearn_and_skips_thin_bars():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(3, 30))
    y = (rng.normal(size=(3, 30)) > 0).astype(float)
    m = np.ones_like(y, dtype=bool)
    m[0, :5] = False
    m[2, :] = False
    m[2, :10] = True
    got = xs_auc_per_bar(torch.tensor(s), torch.tensor(y), torch.tensor(m), min_stocks=20).numpy()
    assert got[0] == pytest.approx(roc_auc_score(y[0, m[0]], s[0, m[0]]))
    assert got[1] == pytest.approx(roc_auc_score(y[1], s[1]))
    assert np.isnan(got[2])


def test_decile_spread_sign():
    score = np.tile(np.arange(40.0), (2, 1))
    nxt = score / 1000
    out = decile_spread(score, nxt, np.ones_like(score, bool))
    assert (out > 0).all()


def _gate(full, nog, rev, pf, pn, pr):
    f = [f"fold{i}" for i in range(1, 7)]
    return evaluate_gate_v2({"full": dict(zip(f, full)), "no_graph": dict(zip(f, nog)),
                             "reversal": dict(zip(f, rev))}, {"full": pf, "no_graph": pn, "reversal": pr})


def test_gate_v2_needs_all_three():
    good = [0.53, 0.52, 0.525, 0.515, 0.52, 0.53]
    worse = [v - 0.005 for v in good]
    assert _gate(good, worse, worse, 0.524, 0.519, 0.519)["verdict"] == "PASS"
    assert _gate(good, worse, good, 0.524, 0.519, 0.524)["verdict"] == "FAIL", "tied the reversal rule"
    assert _gate(good, good, worse, 0.524, 0.524, 0.519)["verdict"] == "FAIL", "tied no_graph"
