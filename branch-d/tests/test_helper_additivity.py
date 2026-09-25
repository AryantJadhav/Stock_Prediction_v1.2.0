"""Helper gate: a useful D improves the blend, a useless one does not; missing prices dropped."""
from __future__ import annotations

import numpy as np
import pandas as pd

from helper_additivity import compare, gate


def _world(d_signal: float, n_days=120, n_stocks=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-05-01", periods=n_days)
    rows = []
    for k, day in enumerate(dates):
        b_part = rng.normal(size=n_stocks)
        d_part = rng.normal(size=n_stocks)
        a1 = 0.3 * b_part + d_signal * d_part + rng.normal(size=n_stocks)
        for i in range(n_stocks):
            rows.append({"date": day, "company_id": f"s{i}", "block": 1 + k * 4 // n_days,
                         "liq_pct": i / n_stocks, "b": b_part[i], "d": d_part[i], "a1": a1[i]})
    w = pd.DataFrame(rows)
    b = w[["date", "company_id", "block", "liq_pct"]].assign(p1=w["b"] + 0.1 * rng.normal(size=len(w)),
                                                              a1=w["a1"])
    d = w[["date", "company_id"]].assign(full=w["d"], no_graph=w["d"], reversal=rng.normal(size=len(w)))
    return b, d


def test_informative_d_passes_and_useless_d_fails():
    b, d = _world(d_signal=0.3)
    good = compare(b, d, 1)
    assert good["variants"]["full"]["blend_minus_b"] > 0.02
    assert good["variants"]["reversal"]["blend_minus_b"] < 0, "noise should dilute B"
    assert gate(good, good)["verdict"] == "PASS"
    b0, d0 = _world(d_signal=0.0, seed=1)
    bad = compare(b0, d0, 1)
    assert gate(bad, bad)["verdict"] == "FAIL"


def test_missing_price_rows_and_small_dates_dropped():
    b, d = _world(d_signal=0.3, n_days=10)
    b.loc[b.index[:5], "a1"] = 0.0
    r = compare(b, d, 1)
    assert r["rows"] == len(b) - 5
    d_small = d[~((d["date"] == d["date"].min()) & (d["company_id"].str[1:].astype(int) >= 15))]
    assert compare(b, d_small, 1)["dates"] == 9, "a date with < 20 stocks was kept"
