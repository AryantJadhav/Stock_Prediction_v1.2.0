"""Bars: calendar filtering, returns that never cross the overnight gap, abnormal returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from branch_d.data.bars import Bars, abnormal_returns, bar_returns, load_bars


def _intraday(days=("2024-01-02", "2024-01-03"), per_day=4):
    ts = [pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=15 + 15 * k) for d in days for k in range(per_day)]
    idx = pd.DatetimeIndex(ts)
    close = pd.DataFrame({"a": np.linspace(100, 107, len(idx)), "b": np.linspace(50, 57, len(idx))},
                         index=idx, dtype=np.float32)
    return Bars("15m", close, close * 0 + 1, idx.normalize())


def test_intraday_first_bar_of_each_day_has_no_return():
    r = bar_returns(_intraday())
    assert r.iloc[0].isna().all() and r.iloc[4].isna().all(), "overnight move leaked into a return"
    assert r.iloc[1:4].notna().all().all() and r.iloc[5:].notna().all().all()


def test_daily_returns_run_between_consecutive_days():
    b = _intraday()
    daily = Bars("1d", b.close.iloc[[0, 4]], b.volume.iloc[[0, 4]], b.day[[0, 4]])
    r = bar_returns(daily)
    assert r.iloc[1].notna().all()


def test_abnormal_return_uses_previous_day_caps():
    b = _intraday()
    r = bar_returns(b)
    caps = pd.DataFrame({"a": [3.0, 3.0], "b": [1.0, 1.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    ab, market = abnormal_returns(r, b.day, caps)
    t = 5   # a bar on 2024-01-03: weights come from 2024-01-02's caps (3:1)
    expected = 0.75 * r.iloc[t]["a"] + 0.25 * r.iloc[t]["b"]
    assert market.iloc[t] == pytest.approx(expected)
    caps2 = caps.copy()
    caps2.loc[pd.Timestamp("2024-01-03")] = [1.0, 99.0]     # same-day caps must not matter
    _ab2, market2 = abnormal_returns(r, b.day, caps2.sort_index())
    assert market2.iloc[t] == pytest.approx(expected)


def test_load_bars_keeps_calendar_dates_and_traded_bars(tmp_path):
    (tmp_path / "15m").mkdir()
    ts = pd.to_datetime(["2024-01-02 09:15", "2024-01-02 09:30", "2024-01-06 09:15", "2024-01-03 09:15"])
    pd.DataFrame({"timestamp": ts, "open": 1.0, "high": 1.0, "low": 1.0, "close": [10.0, 11.0, 12.0, 13.0],
                  "volume": [5, 0, 5, 5], "company_id": "a"}).to_parquet(tmp_path / "15m" / "a.parquet")
    cal = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    b = load_bars("15m", ["a", "missing"], cal, data_dir=tmp_path)
    assert list(b.close["a"]) == [10.0, 13.0], "zero-volume bar or off-calendar (phantom) date kept"
    assert "missing" not in b.close.columns


def test_stock_without_market_cap_gets_abnormal_return_but_no_weight():
    b = _intraday()
    r = bar_returns(b)
    caps = pd.DataFrame({"a": [1.0, 1.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))  # no cap for b
    ab, market = abnormal_returns(r, b.day, caps)
    t = 5
    assert market.iloc[t] == pytest.approx(r.iloc[t]["a"]), "a stock with no cap moved the market"
    assert ab.iloc[t]["b"] == pytest.approx(r.iloc[t]["b"] - r.iloc[t]["a"])
