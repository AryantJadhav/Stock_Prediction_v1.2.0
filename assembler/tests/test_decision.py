"""Decision layer: timing guards, fuzzy sizing, GA, backtest mechanics."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from assembler.decision.backtest import simulate
from assembler.decision.branches import decision_day
from assembler.decision.fuzzy import allocation, size_positions
from assembler.decision.ga import OvernightGA
from assembler.decision.market import Panel, forward_abnormal
from assembler.decision.settings import FUZZY, SHORT

CAL = pd.DatetimeIndex(pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06"]))


@pytest.mark.parametrize("published, expected", [
    ("2025-01-02 15:30:00", "2025-01-02"),   # public by the close -> usable at that close
    ("2025-01-02 15:31:00", "2025-01-03"),   # after the close -> next session's close
    ("2025-01-03 20:00:00", "2025-01-06"),   # Friday evening -> Monday
    ("2025-01-04 10:00:00", "2025-01-06"),   # weekend
])
def test_news_is_used_only_after_it_was_public(published, expected):
    assert decision_day(pd.Series(pd.to_datetime([published])), CAL).iloc[0] == pd.Timestamp(expected)


def test_forward_target_starts_after_the_decision_close():
    idx = pd.bdate_range("2025-01-01", periods=6)
    close = pd.DataFrame({"A": [100, 100, 110, 110, 110, 110.0], "B": [100.0] * 6}, index=idx)
    p = Panel(close, close, close, close, close, close, close.pct_change(), close)
    fwd = forward_abnormal(p, 1, ["A", "B"])
    assert fwd.loc[idx[1], "A"] == pytest.approx(0.05)     # (110/100 - 1) minus median (0.05)
    assert fwd.loc[idx[0], "A"] == pytest.approx(0.0)      # the jump is not visible from day 0's 1-day window


def test_fuzzy_size_grows_with_confidence_and_shrinks_with_news():
    s = np.array([0.50, 0.58, 0.70, 0.70])
    rr = np.array([2.5, 2.5, 2.5, 2.5])
    news = np.array([0, 0, 0, 1.0])
    a = allocation(s, rr, news)
    assert a[0] == pytest.approx(0.0) and a[0] < a[1] < a[2]
    assert a[3] == pytest.approx(a[2] * 0.5), "high news risk halves the size"
    assert allocation(np.array([0.75]), np.array([0.5]), np.array([0.0]))[0] == pytest.approx(0.0), "poor RR -> no trade"


def test_fuzzy_respects_risk_per_trade_and_max_fraction():
    df = pd.DataFrame({"S": [0.8, 0.8], "atr_raw": [0.10, 0.005], "close_raw": [100.0, 100.0], "e_risk_5d": [0.0, 0.0]})
    out = size_positions(df, 1_000_000, "short")
    assert out.loc[0, "fraction"] * out.loc[0, "stop_pct"] <= FUZZY.risk_per_trade + 1e-12
    assert out.loc[1, "fraction"] <= FUZZY.max_fraction + 1e-12
    assert out.loc[1, "shares"] == int(out.loc[1, "amount"] // 100)


def _panel(prices: dict, days):
    close = pd.DataFrame(prices, index=days, dtype=float)
    return Panel(close, close.copy(), close.copy(), close, close * 0 + 1e6, close * 0 + 1e8, close.pct_change(), close)


def test_backtest_stop_target_and_time_exits():
    days = pd.bdate_range("2025-01-01", periods=15)
    p = _panel({"UP": np.r_[100, np.full(14, 120)], "DOWN": np.r_[100, np.full(14, 80)],
                "FLAT": np.full(15, 100.0)}, days)
    sig = pd.DataFrame({"date": days[0], "symbol": ["UP", "DOWN", "FLAT"], "S": 0.9, "atr_raw": 0.03,
                        "close_raw": 100.0, "e_risk_5d": 0.0})
    s = dataclasses.replace(SHORT, cost_round_trip=0.0, max_positions=3)
    res = simulate(sig, p, days[0], days[-1], "fixed", s)
    assert res["exits"] == {"target": 1, "stop": 1, "time": 1}
    assert res["trades"] == 3


def test_ga_keeps_the_informative_indicator():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=120)
    n = 60
    rows = []
    for d in dates:
        good = rng.random(n)
        noise = rng.random((n, 3))
        fwd = (good - 0.5) * 0.04 + rng.normal(0, 0.01, n)
        rows.append(pd.DataFrame({"date": d, "base": rng.random(n), "good": good, "n1": noise[:, 0],
                                  "n2": noise[:, 1], "n3": noise[:, 2], "fwd_10": fwd, "y": (fwd > 0).astype(int)}))
    hist = pd.concat(rows, ignore_index=True)
    s = dataclasses.replace(SHORT, ga_window=120, ga_val=30, embargo=5, ga_population=8, ga_generations=4)
    out = OvernightGA(["base"], ["good", "n1", "n2", "n3"], s, seed=1).run(hist, "fwd_10")
    assert "good" in out["indicators"]
    assert out["fitness"] > 0.1


def test_intraday_bars_are_anchored_and_never_span_the_night():
    from assembler.decision.intraday import bars_panel
    mins = []
    for day in ("2026-08-03", "2026-08-04"):
        t0 = pd.Timestamp(f"{day} 09:15")
        for k in range(60):
            mins.append({"symbol": "A", "minute": t0 + pd.Timedelta(minutes=k), "open": 100.0 + k, "high": 101.0 + k,
                         "low": 99.0 + k, "close": 100.0 + k, "volume": 10.0})
    p = bars_panel(pd.DataFrame(mins), "15min")
    times = [t.strftime("%H:%M") for t in p.close.index]
    assert times[:4] == ["09:15", "09:30", "09:45", "10:00"]
    first_of_day2 = p.close.index.get_loc(pd.Timestamp("2026-08-04 09:15"))
    assert np.isnan(p.ret.iloc[first_of_day2, 0]), "a return crossed the overnight gap"


def test_service_answers_from_the_latest_decisions(tmp_path):
    from assembler.decision.service import Store, decide
    rows = pd.DataFrame({"date": pd.Timestamp("2026-10-15"), "symbol": ["ABDL", "M&M"], "S": [0.64, 0.50],
                         "rank_pct": [1.0, 0.5], "universe": 2, "close_raw": [739.25, 2861.7], "atr_raw": 0.03,
                         "e_risk_5d": [0.01, float("nan")], "stop_pct": 0.06, "target_pct": 0.09, "risk_reward": [2.6, 1.5],
                         "allocation": [1.0, 0.0], "fraction": [0.08, 0.0], "amount": [80000.0, 0.0], "shares": [108, 0],
                         "stop_price": [694.9, 2690.0], "target_price": [805.8, 3119.2]})
    rows.to_parquet(tmp_path / "short_term_latest.parquet", index=False)
    store = Store(tmp_path)
    status, body = decide(store, "ABDL", "5m", "short", 1e6)
    assert status == 200 and body["direction"] == "UP" and body["decision"]["shares"] == 108
    assert body["probabilities"] == {"UP": 0.64, "DOWN": 0.36}
    status, body = decide(store, "M&M", "5m", "short", 1e6)
    assert body["direction"] == "NEUTRAL" and body["decision"]["news_risk"] is None
    assert decide(store, "NOPE", "5m", "short", 1e6)[1]["reason"] == "model_missing"
    assert decide(store, "ABDL", "5m", "long", 1e6)[1]["reason"] == "model_missing"        # no long file yet
    assert decide(store, "ABDL", "5m", "intraday_15m", 1e6)[0] == 422


def test_service_serves_each_intraday_horizon_from_its_own_file(tmp_path):
    from assembler.decision.service import Store, decide
    bar = pd.Timestamp.now().normalize() + pd.Timedelta(hours=11, minutes=30)
    base = {"symbol": ["ABDL"], "rank_pct": [1.0], "universe": 1, "close_raw": [739.25], "atr_raw": 0.004,
            "e_risk_5d": [0.0], "stop_pct": 0.004, "target_pct": 0.006, "risk_reward": [1.6], "allocation": [0.5],
            "fraction": [0.05], "amount": [50000.0], "shares": [67], "stop_price": [736.3], "target_price": [743.7]}
    for name, s, left in (("5m", 0.60, 44), ("15m", 0.40, 14), ("45m", 0.50, 2)):
        pd.DataFrame({**base, "date": [bar], "S": [s], "bars_left": [left]}).to_parquet(
            tmp_path / f"intraday_{name}_latest.parquet", index=False)
    store = Store(tmp_path)
    s5, b5 = decide(store, "ABDL", "5m", "intraday_5m", 1e6)
    assert s5 == 200 and b5["direction"] == "UP" and b5["horizon_bars"] == 1
    assert b5["window_end"].endswith("11:35:00")                     # the 5-minute bar's close
    _, b15 = decide(store, "ABDL", "5m", "intraday_15m", 1e6)
    assert b15["direction"] == "DOWN" and b15["window_end"].endswith("11:45:00")
    _, b45 = decide(store, "ABDL", "5m", "intraday_45m", 1e6)
    assert b45["horizon_bars"] == 3 and b45["decision"]["bars_left"] == 2
    _, alias = decide(store, "ABDL", "5m", "intraday", 1e6)           # older clients: 15 minutes
    assert alias["period"] == "intraday_15m"
    assert decide(store, "ABDL", "5m", "intraday_1h", 1e6)[0] == 400


def test_live_intraday_never_scores_a_bar_still_being_formed():
    from assembler.decision.intraday_live import closed_bars
    m = pd.DataFrame({"minute": pd.date_range("2026-10-16 10:00", "2026-10-16 10:16", freq="min")})
    now = pd.Timestamp("2026-10-16 10:16:20")
    assert closed_bars(m, 5, now)["minute"].max() == pd.Timestamp("2026-10-16 10:14")
    assert closed_bars(m, 15, now)["minute"].max() == pd.Timestamp("2026-10-16 10:14")
    assert closed_bars(m, 15, pd.Timestamp("2026-10-16 10:14:59")).empty      # the 10:00 bar is still open


def test_covered_symbols_are_those_in_both_daily_periods(tmp_path):
    from assembler.decision.service import Store, covered
    assert covered(Store(tmp_path)) == []
    pd.DataFrame({"symbol": ["A", "B", "C"], "date": pd.Timestamp("2026-10-15")}).to_parquet(tmp_path / "short_term_latest.parquet")
    assert covered(Store(tmp_path)) == ["A", "B", "C"]
    pd.DataFrame({"symbol": ["b", "c", "d"], "date": pd.Timestamp("2026-10-01")}).to_parquet(tmp_path / "long_term_latest.parquet")
    assert covered(Store(tmp_path)) == ["B", "C"]


def test_intraday_sizes_a_short_sale_as_the_mirror_of_a_buy():
    from assembler.decision.fuzzy import size_both_sides
    df = pd.DataFrame({"symbol": ["UP", "DOWN", "FLAT"], "S": [0.70, 0.30, 0.50], "atr_raw": 0.004,
                       "close_raw": 100.0, "e_risk_5d": 0.0})
    out = size_both_sides(df, 1e6, "intraday", 0.55).set_index("symbol")
    assert out["side"].to_dict() == {"UP": "long", "DOWN": "short", "FLAT": "none"}
    up, down = out.loc["UP"], out.loc["DOWN"]
    assert up["stop_price"] < 100 < up["target_price"]
    assert down["target_price"] < 100 < down["stop_price"]
    assert down["fraction"] == pytest.approx(up["fraction"]) and down["shares"] == up["shares"] > 0
    assert down["stop_price"] - 100 == pytest.approx(100 - up["stop_price"])
    assert out.loc["FLAT", "shares"] == 0 and out.loc["FLAT", "fraction"] == 0


def test_service_says_when_an_intraday_suggestion_is_a_short_sale(tmp_path):
    from assembler.decision.service import Store, decide
    bar = pd.Timestamp.now().normalize() + pd.Timedelta(hours=11, minutes=30)
    pd.DataFrame({"date": [bar, bar], "symbol": ["ABDL", "M&M"], "S": [0.30, 0.50], "rank_pct": [0.0, 0.5],
                  "universe": 2, "close_raw": [739.25, 2861.7], "atr_raw": 0.004, "e_risk_5d": [0.0, 0.0],
                  "stop_pct": 0.004, "target_pct": 0.006, "risk_reward": [1.6, 1.0], "allocation": [0.5, 0.0],
                  "fraction": [0.05, 0.0], "amount": [50000.0, 0.0], "shares": [67, 0],
                  "stop_price": [742.2, 2850.3], "target_price": [734.8, 2878.9], "bars_left": [44, 44],
                  "side": ["short", "none"]}).to_parquet(tmp_path / "intraday_5m_latest.parquet", index=False)
    store = Store(tmp_path)
    _, body = decide(store, "ABDL", "5m", "intraday_5m", 1e6)
    assert body["direction"] == "DOWN" and body["decision"]["side"] == "short" and body["decision"]["shares"] == 67
    assert body["decision"]["short_allowed"] is True
    assert decide(store, "M&M", "5m", "intraday_5m", 1e6)[1]["decision"]["side"] == "none"
