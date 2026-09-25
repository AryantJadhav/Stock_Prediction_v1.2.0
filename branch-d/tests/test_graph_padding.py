"""A missing day must stay missing when correlations are estimated."""
from __future__ import annotations

import numpy as np
import pandas as pd

from branch_d.graph import build_adjacency


def test_gap_days_do_not_invent_zero_returns():
    """Two identical series, one missing every third day.

    Pairwise-complete returns stay perfectly correlated. Forward-filling the
    gaps would invent a zero return on each gap day and a two-day return the
    day after, pulling |corr| to about 0.67.
    """
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-03", periods=400)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    a = pd.DataFrame({"company_id": "a", "date": dates, "close": close})
    b = a.assign(company_id="b")[np.arange(400) % 3 != 1]
    frame = pd.concat([a, b])
    frame[["sector", "industry", "sub_industry"]] = "Unknown"
    g = build_adjacency(frame, pd.DatetimeIndex(dates), correlation_threshold=0.9, min_overlap=50)
    assert g.n_correlation_edges == 1
