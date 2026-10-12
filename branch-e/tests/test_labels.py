"""Leak guards: which day's move an announcement is labelled with, and point-in-time liquidity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from branch_e.announcements import attach_labels, drop_routine, reaction_day, split_of
from branch_e.prices import build_prices
from branch_e.settings import Settings

CAL = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"]))  # 01-04 holiday


def _rd(ts: str) -> pd.Timestamp:
    return reaction_day(pd.Series(pd.to_datetime([ts])), CAL).iloc[0]


@pytest.mark.parametrize("published, expected", [
    ("2024-01-02 08:00:00", "2024-01-02"),   # before the open -> that day's move
    ("2024-01-02 09:15:00", "2024-01-03"),   # the open itself already traded -> next day
    ("2024-01-02 13:00:00", "2024-01-03"),   # during the session -> next day
    ("2024-01-02 15:30:00", "2024-01-03"),   # at / after the close -> next day
    ("2024-01-03 20:00:00", "2024-01-05"),   # skips the holiday
    ("2024-01-04 08:00:00", "2024-01-05"),   # pre-open on a holiday -> next trading day
    ("2024-01-06 10:00:00", None),           # after the last trading day -> no label
])
def test_reaction_day_never_uses_a_day_that_traded_before_the_news(published, expected):
    got = _rd(published)
    assert (pd.isna(got) if expected is None else got == pd.Timestamp(expected))


def _raw(days, symbols, closes, turnover=2e7):
    rows = []
    for j, s in enumerate(symbols):
        prev = 100.0
        for i, d in enumerate(days):
            c = closes[s][i]
            rows.append({"trade_date": d, "symbol": s, "series": "EQ", "close": c, "prev_close": prev,
                         "turnover": turnover if not callable(turnover) else turnover(s, i)})
            prev = c
    return pd.DataFrame(rows)


def test_abnormal_return_and_crash_label():
    days = pd.bdate_range("2024-01-01", periods=30)
    syms = [f"S{i}" for i in range(1100)]
    closes = {s: [100.0] * 30 for s in syms}
    closes["S0"] = [100.0] * 25 + [90.0] * 5            # -10 % on day 25
    p = build_prices(_raw(days, syms, closes))
    ann = pd.DataFrame({"news_id": ["1", "2"], "symbol": ["S0", "S1"], "category": ["Results", "Results"],
                        "headline": ["loss", "fine"],
                        "published": [days[24] + pd.Timedelta(hours=18), days[24] + pd.Timedelta(hours=18)]})
    lab = attach_labels(ann, p, Settings())
    assert list(lab["crash"]) == [1, 0]
    assert lab.loc[0, "abnormal"] == pytest.approx(-0.10)
    assert (lab["reaction_day"] == days[25]).all()


def test_liquidity_uses_only_prior_days():
    days = pd.bdate_range("2024-01-01", periods=30)
    syms = [f"S{i}" for i in range(1100)]
    closes = {s: [100.0] * 30 for s in syms}
    # S0 trades heavily from day 16. On day 25 the 20 PRIOR days hold 11 light and 9 heavy
    # (median light -> illiquid); counting day 25 itself would make it 10/10 (median heavy).
    p = build_prices(_raw(days, syms, closes, turnover=lambda s, i: (1e9 if i >= 16 else 1e3) if s == "S0" else 2e7))
    assert not p.liquid.loc[days[25], "S0"], "same-day turnover made a stock liquid"
    assert p.liquid.loc[days[27], "S0"], "a majority of heavy prior days should make it liquid"


def test_split_with_embargo():
    cal = pd.bdate_range("2023-12-01", "2024-08-30")
    s = Settings()
    sp = split_of(pd.Series(cal), cal, s)
    v0 = cal.searchsorted(pd.Timestamp(s.val_start))
    assert (sp.iloc[v0 - s.embargo_days:v0] == "embargo").all()
    assert sp.iloc[v0 - s.embargo_days - 1] == "train"
    assert (sp[pd.Series(cal) >= pd.Timestamp(s.test_start)] == "test").all()


def test_routine_filter_is_case_insensitive():
    df = pd.DataFrame({"category": ["Trading Window", "TRADING WINDOW", "Credit Rating"]})
    assert list(drop_routine(df)["category"]) == ["Credit Rating"]
