"""Live paper account (paper_live): only published buys are traded, by the October test's rules, open
positions stay open until the session's last bar, and each day starts from the previous day's value."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from assembler.decision import paper_live
from assembler.decision.paper_live import DECISION_COLS, FUND

DAY = pd.Timestamp("2026-10-23")


def at(clock: str) -> pd.Timedelta:
    return pd.Timedelta(f"{clock}:00")


def minutes(day: pd.Timestamp, until: str, prices: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    """1-minute bars from 09:15 up to `until` (exclusive) at 100, with chosen closes per 5-minute bar."""
    stamps = pd.date_range(day + pd.Timedelta("9h15min"), day + at(until), freq="1min", inclusive="left")
    rows = []
    for sym in ("A", "B"):
        for t in stamps:
            bar = t.floor("5min").strftime("%H:%M")
            c = (prices or {}).get(sym, {}).get(bar, 100.0)
            rows.append({"symbol": sym, "minute": t, "open": c, "high": c, "low": c, "close": c, "volume": 10.0})
    return pd.DataFrame(rows)


def buy(stamp: str, symbol: str = "A", S: float = 0.7, close: float = 100.0, fraction: float = 0.1,
        day: pd.Timestamp = DAY) -> pd.DataFrame:
    return pd.DataFrame([{"date": day + at(stamp), "symbol": symbol, "S": S, "close_raw": close,
                          "fraction": fraction, "stop_price": close * 0.9, "target_price": close * 1.1, "shares": 5}])


def run(tmp_path, now: str, prices=None, day: pd.Timestamp = DAY) -> dict:
    return paper_live.update(minutes(day, now, prices), day + at(now), tmp_path, tmp_path / "latest.json")


def test_a_published_buy_is_held_one_bar_without_costs(tmp_path):
    paper_live.record(buy("10:00"), tmp_path)
    body = run(tmp_path, "10:16", {"A": {"10:05": 102.0}})
    a = body["accounts"]["no_cost"]
    shares = int(0.1 * FUND // 100)
    assert a["closed_trades"] == [{"symbol": "A", "shares": shares, "entry_time": "10:05", "exit_time": "10:10",
                                   "entry_price": 100.0, "exit_price": 102.0, "exit_reason": "time",
                                   "pnl": shares * 2.0}]
    assert a["value"] == FUND + shares * 2.0 and a["open_positions"] == [] and a["win_rate"] == 1.0
    assert a["costs_paid"] == 0 and set(body["accounts"]) == {"no_cost"}


def test_only_buys_that_were_published_are_traded(tmp_path):
    out = pd.concat([buy("10:00"), buy("10:00", "B").assign(shares=0)])
    assert paper_live.record(out, tmp_path) == 1
    paper_live.record(buy("10:00", S=0.8), tmp_path)                 # the same bar again: kept once
    dec = pd.read_parquet(tmp_path / "decisions_20261023.parquet")
    assert list(dec.columns) == DECISION_COLS and dec["symbol"].tolist() == ["A"] and dec["S"].tolist() == [0.8]
    body = run(tmp_path, "10:16")
    assert [t["symbol"] for t in body["accounts"]["no_cost"]["closed_trades"]] == ["A"]


def test_a_position_on_the_newest_bar_stays_open_and_is_marked_to_market(tmp_path):
    paper_live.record(buy("10:05"), tmp_path)
    body = run(tmp_path, "10:11", {"A": {"10:05": 100.0}})
    a = body["accounts"]["no_cost"]
    assert a["closed_trades"] == [] and [p["symbol"] for p in a["open_positions"]] == ["A"]
    assert a["open_positions"][0]["entry_time"] == "10:10" and a["invested"] > 0
    assert a["cash"] + a["invested"] == pytest.approx(a["value"])
    assert body["session_closed"] is False and body["last_bar"] == "10:10"


def test_the_bar_still_being_formed_is_not_used(tmp_path):
    paper_live.record(buy("10:00"), tmp_path)
    body = run(tmp_path, "10:08", {"A": {"10:05": 120.0}})          # 10:05 bar has only 3 of its 5 minutes
    assert body["last_bar"] == "10:05" and body["accounts"]["no_cost"]["closed_trades"] == []


def test_everything_is_closed_on_the_sessions_last_bar(tmp_path):
    paper_live.record(buy("15:20"), tmp_path)
    assert paper_live.needs_close_out(DAY + at("15:31"), tmp_path) is False   # nothing traded yet
    run(tmp_path, "15:26")
    assert paper_live.needs_close_out(DAY + at("15:31"), tmp_path) is True
    assert paper_live.needs_close_out(DAY + at("15:28"), tmp_path) is False   # not after the close yet
    body = run(tmp_path, "15:31", {"A": {"15:25": 101.0}})
    a = body["accounts"]["no_cost"]
    assert body["session_closed"] is True and a["open_positions"] == []
    assert a["closed_trades"][0]["exit_reason"] in ("time", "session_end")
    assert paper_live.needs_close_out(DAY + at("15:36"), tmp_path) is False


def test_each_day_starts_from_the_previous_days_value(tmp_path):
    paper_live.record(buy("10:00"), tmp_path)
    first = run(tmp_path, "10:16", {"A": {"10:05": 110.0}})          # the target: +10 % on 10 % of the fund
    nxt = DAY + pd.Timedelta(days=3)
    body = run(tmp_path, "09:31", day=nxt)
    for key in ("no_cost",):
        assert body["accounts"][key]["start_value"] == first["accounts"][key]["value"]
        assert body["accounts"][key]["today_pnl"] == 0
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["started"] == "2026-10-23" and [d["day"] for d in latest["days"]] == ["2026-10-23", "2026-10-26"]
    assert latest["accounts"]["no_cost"]["total_pnl"] == pytest.approx(first["accounts"]["no_cost"]["total_pnl"])


def test_no_bar_recorded_today_writes_nothing(tmp_path):
    m = minutes(DAY - pd.Timedelta(days=1), "15:30")
    assert paper_live.update(m, DAY + at("09:20"), tmp_path, tmp_path / "latest.json") is None
    assert not (tmp_path / "latest.json").exists()


def test_service_serves_the_paper_account(tmp_path):
    from assembler.decision.service import pnl
    status, body = pnl(tmp_path)
    assert status == 404 and body["reason"] == "no_data"
    today = pd.Timestamp.now().normalize()
    paper_live.update(minutes(today, "10:01"), today + at("10:01"), tmp_path / "paper", tmp_path / "paper_5m_latest.json")
    status, body = pnl(tmp_path)
    assert status == 200 and body["today"] is True and set(body["accounts"]) == {"no_cost"}
    assert np.isclose(body["accounts"]["no_cost"]["value"], FUND)
