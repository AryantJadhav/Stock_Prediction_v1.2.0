"""The macro timing rule: an Indian date only ever sees macro closes dated before it."""
from __future__ import annotations

import numpy as np
import pandas as pd

from branch_d.config import DataConfig
from branch_d.data.loader import lag_to_calendar, load_data


def test_same_date_macro_close_is_never_used():
    series = pd.Series([10.0, 20.0, 30.0], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    cal = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    got = lag_to_calendar(series, pd.DatetimeIndex(cal), max_staleness_days=7)
    # On Jan 2 the Jan 2 US bar has not closed yet when India closes; only Jan 1's has.
    assert got.tolist() == [10.0, 20.0, 30.0]


def test_macro_holiday_uses_last_prior_bar():
    series = pd.Series([10.0, 30.0], index=pd.to_datetime(["2024-07-03", "2024-07-05"]))
    got = lag_to_calendar(series, pd.DatetimeIndex(pd.to_datetime(["2024-07-05", "2024-07-08"])), 7)
    assert got.tolist() == [10.0, 30.0]


def test_stale_macro_value_is_missing_not_carried_forward():
    series = pd.Series([10.0], index=pd.to_datetime(["2024-01-01"]))
    got = lag_to_calendar(series, pd.DatetimeIndex(pd.to_datetime(["2024-01-05", "2024-03-01"])), 7)
    assert got.iloc[0] == 10.0
    assert np.isnan(got.iloc[1])


def test_load_data_adds_unlabelled_macro_nodes(synthetic_files):
    corpus_path, macro_dir, dates = synthetic_files
    cfg = DataConfig(stock_corpus=corpus_path, macro_dir=macro_dir,
                     macro_files={"macro:CRUDEOIL": "CRUDE.csv"},
                     start=str(dates[0].date()), end=str(dates[-1].date()))
    data = load_data(cfg)
    macro = data.frame[data.frame.company_id == "macro:CRUDEOIL"]
    assert (macro[["sector", "industry", "sub_industry"]] == "Unknown").all().all()
    assert len(macro) == len(data.calendar) - 1          # first date has no prior macro bar
    assert data.macro_coverage["macro:CRUDEOIL"] > 0.99
    assert "macro:CRUDEOIL" not in set(data.universe.company_id)
