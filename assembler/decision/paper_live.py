"""Live paper trading of the 5-minute intraday decisions (the app's Live P&L page).

A Rs 1 lakh paper account follows the 5-minute model's suggested trades as the live loop publishes
them -- buys, and short sales (sold first, bought back the same day) -- with the rules of the October
test (`backtest_oct.account`): highest confidence first, whole shares, the Fuzzy Logic controller's
fraction of the account's current value, at most 20 positions, out at the stop, at the target, after
one bar or at the session's end -- never carried overnight.
Entry is at the close of the bar the decision was made on. Trading costs are not included.

Every cycle the live loop (intraday_live) adds that cycle's buys to paper_5m/decisions_<day>.parquet
and replays the whole day on the bars recorded so far, so a restart loses nothing and only decisions
actually published live are traded. The account starts the day at its value at the end of the
previous day it traded. The result goes to paper_5m/day_<day>.json and, for the prediction service's
/pnl endpoint, artifacts/live/paper_5m_latest.json.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision.intraday import bars_panel
from assembler.decision.intraday_multi import HORIZONS, bars_left
from assembler.decision.settings import OUT

LIVE = OUT / "live"
PAPER = LIVE / "paper_5m"
LATEST = LIVE / "paper_5m_latest.json"
FUND = 100_000.0
H = HORIZONS["5m"]
ACCOUNTS = {"no_cost": ("Without costs", 0.0)}
DECISION_COLS = ["date", "symbol", "side", "S", "close_raw", "fraction", "stop_price", "target_price"]
SESSION_END = pd.Timedelta(hours=15, minutes=31)          # the 15:25 bar has closed and been recorded
CLOSE_OUT_UNTIL = pd.Timedelta(hours=18)


def _write_json(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1, default=_plain), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _plain(x):
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    raise TypeError(type(x))


def _num(x, digits: int = 2):
    return None if x is None or not math.isfinite(float(x)) else round(float(x), digits)


def _clock(t: pd.Timestamp) -> str:
    """A bar is labelled by its start; what happened on it is known when it closes."""
    return (pd.Timestamp(t) + pd.Timedelta(minutes=H.bar_minutes)).strftime("%H:%M")


def record(out: pd.DataFrame, folder: Path = PAPER) -> int:
    """Add one cycle's suggested trades (shares > 0) to the day's decision file; returns how many."""
    out = out if "side" in out else out.assign(side="long")
    buys = out.loc[out["shares"] > 0, DECISION_COLS].copy()
    if buys.empty:
        return 0
    day = pd.Timestamp(buys["date"].max()).normalize()
    path = folder / f"decisions_{day:%Y%m%d}.parquet"
    if path.exists():
        buys = pd.concat([pd.read_parquet(path), buys], ignore_index=True)
    buys["side"] = buys["side"].fillna("long")              # rows (or a file) from before shorts existed
    buys = buys.drop_duplicates(["date", "symbol"], keep="last").sort_values(["date", "S"], ascending=[True, False])
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    buys.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return int((out["shares"] > 0).sum())


def _days(folder: Path) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("day_*.json"))]


def opening_values(folder: Path, day: pd.Timestamp) -> dict[str, float]:
    """Each account's value at the end of the last earlier day it traded (Rs 1 lakh on the first day)."""
    earlier = [d for d in _days(folder) if d["day"] < f"{day:%Y-%m-%d}"]
    return {k: (earlier[-1]["accounts"][k]["value"] if earlier else FUND) for k in ACCOUNTS}


def _account_view(label: str, cost: float, start_value: float, summary: dict, trades: pd.DataFrame,
                  equity: pd.Series) -> dict:
    open_rows = []
    for q in summary["open_positions"]:
        sign = -1 if q["side"] == "short" else 1
        unreal = sign * q["shares"] * (q["last"] - q["entry_px"]) - q["cost_in"]
        open_rows.append({"symbol": q["symbol"], "side": q["side"], "shares": int(q["shares"]),
                          "entry_time": _clock(q["entry"]),
                          "entry_price": _num(q["entry_px"]), "last_price": _num(q["last"]),
                          "stop_price": _num(q["stop"]), "target_price": _num(q["target"]),
                          "invested": _num(q["shares"] * q["entry_px"]), "pnl": _num(unreal)})
    closed = []
    for _, t in trades.iterrows():
        closed.append({"symbol": t["symbol"], "side": t["side"], "shares": int(t["shares"]),
                       "entry_time": _clock(t["entry"]),
                       "exit_time": _clock(t["exit"]), "entry_price": _num(t["entry_px"]),
                       "exit_price": _num(t["exit_px"]), "exit_reason": t["why"], "pnl": _num(t["pnl"])})
    value = summary["final"]
    peak = equity.cummax()
    return {
        "label": label, "cost_round_trip": cost, "start_value": _num(start_value), "value": _num(value),
        "today_pnl": _num(value - start_value), "today_return": _num(value / start_value - 1, 6),
        "total_pnl": _num(value - FUND), "total_return": _num(value / FUND - 1, 6),
        "cash": _num(summary["cash"]), "invested": _num(sum(r["invested"] for r in open_rows)),
        "realised_pnl": _num(trades["pnl"].sum() if len(trades) else 0.0),
        "unrealised_pnl": _num(sum(r["pnl"] for r in open_rows)),
        "costs_paid": _num(summary["costs_paid"] + sum(q["cost_in"] for q in summary["open_positions"])),
        "trades": len(closed), "winning_trades": int((trades["pnl"] > 0).sum()) if len(trades) else 0,
        "win_rate": _num((trades["pnl"] > 0).mean(), 4) if len(trades) else None,
        "max_drawdown": _num(((equity - peak) / peak).min(), 6),
        "exits": {str(k): int(v) for k, v in (trades["why"].value_counts().items() if len(trades) else [])},
        "equity": [{"time": _clock(t), "value": _num(v)} for t, v in equity.items()],
        "open_positions": sorted(open_rows, key=lambda r: r["entry_time"]),
        "closed_trades": closed[::-1],                          # newest first
    }


def update(minutes: pd.DataFrame, now: pd.Timestamp, folder: Path = PAPER, latest: Path = LATEST) -> dict | None:
    """Replay today's published buys on today's closed 5-minute bars; None when no bar is recorded yet."""
    from assembler.decision.backtest_oct import account      # imports intraday_live, which imports this module
    day = now.normalize()
    m = minutes[(minutes["minute"] >= day) & (minutes["minute"] < now.floor(f"{H.bar_minutes}min"))]
    if m.empty:
        return None
    p = bars_panel(m, H.bar)
    if p.close.empty:
        return None
    path = folder / f"decisions_{day:%Y%m%d}.parquet"
    dec = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=DECISION_COLS)
    dec = dec[dec["symbol"].isin(set(p.close.columns)) & dec["date"].isin(set(p.close.index))]
    opening = opening_values(folder, day)
    last = p.close.index[-1]
    body = {
        "horizon": H.name, "fund": FUND, "day": f"{day:%Y-%m-%d}", "updated": pd.Timestamp.now().isoformat(timespec="seconds"),
        "last_bar": _clock(last), "session_closed": bool(bars_left(pd.Series([last]), H).iloc[0] <= 0),
        "decisions_traded": int(len(dec)), "first_decision": _clock(dec["date"].min()) if len(dec) else None,
        "accounts": {},
    }
    for key, (label, cost) in ACCOUNTS.items():
        summary, trades, equity = account(dec, p, H, start=day, end=day, cost=cost, fund=opening[key], open_end=True)
        body["accounts"][key] = _account_view(label, cost, opening[key], summary, trades, equity)
    _write_json(folder / f"day_{day:%Y%m%d}.json", body)
    history = [{"day": d["day"], **{k: {f: d["accounts"][k][f] for f in ("start_value", "value", "today_pnl", "trades", "win_rate")}
                                    for k in ACCOUNTS}} for d in _days(folder)]
    started = history[0]["day"] if history else body["day"]
    _write_json(latest, {**body, "started": started, "days": history})
    return body


def needs_close_out(now: pd.Timestamp, folder: Path = PAPER) -> bool:
    """After 15:31 on a day the account traded but has not yet seen the session's last bar."""
    t = now - now.normalize()
    path = folder / f"day_{now:%Y%m%d}.json"
    if now.weekday() >= 5 or not SESSION_END <= t <= CLOSE_OUT_UNTIL or not path.exists():
        return False
    return not json.loads(path.read_text(encoding="utf-8"))["session_closed"]
