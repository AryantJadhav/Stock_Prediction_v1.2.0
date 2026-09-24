"""Model wiring, metrics that refuse to invent numbers, the gate rules, link resolution."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from branch_d.data.macro_links import resolve_hard_links
from branch_d.evaluation.gate import evaluate_gate
from branch_d.evaluation.metrics import auc_or_none, daily_aucs, direction_metrics
from branch_d.graph import normalise
from branch_d.model import TRNetGCN


def _chain(n=4):
    a = np.zeros((n, n))
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1.0
    return normalise(sp.csr_matrix(a))


def _logits_after_poking(model, node, n=4, lag=5):
    torch.manual_seed(0)
    x = torch.randn(1, n, lag)
    base = model(x)
    x2 = x.clone()
    x2[0, node] += 3.0
    return (model(x2) - base).abs()[0]


def test_output_shape_and_graph_not_in_checkpoint():
    torch.manual_seed(0)
    m = TRNetGCN(lag=5, a_hat=_chain())
    assert m(torch.randn(7, 4, 5)).shape == (7, 4)
    assert "a_hat" not in m.state_dict()


def test_identity_adjacency_isolates_every_node():
    torch.manual_seed(0)
    m = TRNetGCN(lag=5, a_hat=sp.identity(4, format="csr"))
    d = _logits_after_poking(m, node=0)
    assert d[0] > 0 and torch.all(d[1:] == 0)


def test_two_layers_reach_exactly_two_hops():
    torch.manual_seed(0)
    m = TRNetGCN(lag=5, a_hat=_chain())
    with torch.no_grad():                       # keep ReLUs open so reach is structural
        m.b0.fill_(10.0)
        m.b1.fill_(10.0)
    d = _logits_after_poking(m, node=0)
    assert d[1] > 0 and d[2] > 0, "one- and two-hop neighbours should respond"
    assert d[3] == 0, "a three-hop node responded to a two-layer GCN"


def test_uncomputable_metrics_are_none_not_zero():
    assert auc_or_none(np.ones(5), np.linspace(0, 1, 5)) is None
    m = direction_metrics(np.array([0, 1, 1, 0.]), np.full(4, 0.7))
    assert m["mcc"] is None and "mcc_not_computed" in m
    assert m["accuracy"] == 0.5 and m["majority_accuracy"] == 0.5


def test_daily_auc_skips_thin_days():
    y = np.array([[1, 0, 1, 0], [1, 1, 1, 1.]])
    p = np.array([[.9, .1, .8, .2], [.5, .5, .5, .5]])
    mask = np.ones_like(y, dtype=bool)
    assert daily_aucs(y, p, mask, min_stocks=4) == [1.0]
    assert daily_aucs(y, p, mask, min_stocks=5) == []


def _gate(full, nog, sg, pf, pn, ps):
    folds = [f"fold{i}" for i in range(1, 7)]
    return evaluate_gate({"full": dict(zip(folds, full)), "no_graph": dict(zip(folds, nog)),
                          "stock_graph": dict(zip(folds, sg))},
                         {"full": pf, "no_graph": pn, "stock_graph": ps})


def test_gate_passes_only_when_both_criteria_hold():
    good = [0.52, 0.51, 0.515, 0.505, 0.51, 0.52]
    worse = [v - 0.005 for v in good]
    assert _gate(good, worse, worse, 0.513, 0.508, 0.508)["verdict"] == "PASS"
    # beats chance but not the no-graph control -> FAIL
    assert _gate(good, good, worse, 0.513, 0.513, 0.508)["verdict"] == "FAIL"
    # beats the control but only 4 folds above chance -> FAIL
    weak = [0.52, 0.51, 0.49, 0.495, 0.51, 0.52]
    assert _gate(weak, [v - .01 for v in weak], weak, 0.509, 0.499, 0.509)["verdict"] == "FAIL"


def test_gate_macro_question_is_reported_but_does_not_gate():
    good = [0.52, 0.51, 0.515, 0.505, 0.51, 0.52]
    g = _gate(good, [v - .005 for v in good], [v + .001 for v in good], 0.513, 0.508, 0.514)
    assert g["verdict"] == "PASS" and g["M_macro_nodes_beat_stock_graph"]["pass"] is False


def test_hard_links_resolve_symbols_and_industries_and_report_misses():
    uni = pd.DataFrame({"company_id": ["a", "b", "c"], "symbol": ["ONGC", "TCS", "INFY"],
                        "industry": ["Oil", "Information Technology", "Information Technology"]})
    links = {"macro:X": [("ONGC", ""), ("NOPE", ""), ("industry:Information Technology", "")]}
    got, missing = resolve_hard_links(uni, links)
    assert got == {"macro:X": ["a", "b", "c"]}
    assert missing == {"macro:X": ["NOPE"]}


def test_duplicate_symbol_is_an_error():
    uni = pd.DataFrame({"company_id": ["a", "b"], "symbol": ["X", "X"], "industry": ["i", "i"]})
    with pytest.raises(ValueError, match="more than one"):
        resolve_hard_links(uni, {"m": [("X", "")]})
