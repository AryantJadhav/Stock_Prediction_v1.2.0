"""Portfolio simulation for the short-term period, with costs, stops and targets.

Each decision date (at the close): candidates with confidence >= min_confidence, highest
first, fill free slots up to `max_positions`. A position is bought at that close and held
up to `horizon` sessions; it is sold at its stop or target if the day's low / high touches
it (if both on the same day, the stop is assumed -- the worse case), else at the close
`horizon` sessions later. Costs are charged on every round trip. Equity is marked to
market every session.

Sizing: "fuzzy" uses the Fuzzy Logic Controller's fraction of current equity; "fixed"
puts 1 / max_positions of equity in every trade -- same signals, same stops, same exits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from assembler.decision.fuzzy import size_positions
from assembler.decision.market import Panel
from assembler.decision.settings import FUZZY, SHORT, Fuzzy, ShortTerm


def simulate(signals: pd.DataFrame, panel: Panel, start, end, sizing: str, s: ShortTerm = SHORT,
             f: Fuzzy = FUZZY, period: str = "short", fund: float = 1_000_000.0) -> dict:
    cal = panel.close.index
    cal = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    sig = signals[(signals["S"] >= s.min_confidence)].copy()
    sig = size_positions(sig, fund, period, f) if sizing == "fuzzy" else sig.assign(
        stop_pct=f.stop_atr[period] * sig["atr_raw"], target_pct=f.target_atr[period] * sig["atr_raw"])
    by_day = {d: g.sort_values("S", ascending=False) for d, g in sig.groupby("date")}
    cash, open_pos, equity, trades = fund, [], [], []
    close, high, low = panel.close, panel.high, panel.low
    for i, day in enumerate(cal):
        # 1. exits
        still = []
        for p in open_pos:
            sym = p["symbol"]
            h, l, c = high.at[day, sym], low.at[day, sym], close.at[day, sym]
            exit_px, why = None, None
            if np.isfinite(l) and l <= p["stop"]:
                exit_px, why = p["stop"], "stop"
            elif np.isfinite(h) and h >= p["target"]:
                exit_px, why = p["target"], "target"
            elif p["held"] + 1 >= s.horizon and np.isfinite(c):     # today is session `held + 1` after entry
                exit_px, why = c, "time"
            if exit_px is None:
                p["held"] += 1
                p["last"] = c if np.isfinite(c) else p["last"]
                still.append(p)
                continue
            value = p["units"] * exit_px
            cash += value - p["cost_half"]
            trades.append({"symbol": sym, "entry": p["entry_day"], "exit": day, "why": why,
                           "ret": exit_px / p["entry_px"] - 1 - s.cost_round_trip})
        open_pos = still
        # 2. mark to market
        eq = cash + sum(p["units"] * p["last"] for p in open_pos)
        equity.append(eq)
        # 3. entries at today's close
        if day in by_day:
            free = s.max_positions - len(open_pos)
            held = {p["symbol"] for p in open_pos}
            for _, r in by_day[day].iterrows():
                if free <= 0:
                    break
                if r["symbol"] in held:
                    continue
                px = close.at[day, r["symbol"]] if r["symbol"] in close.columns else np.nan
                if not np.isfinite(px):
                    continue
                frac = r["fraction"] if sizing == "fuzzy" else 1.0 / s.max_positions
                amount = min(frac * eq, cash)
                if amount <= 0:
                    continue
                cost_half = amount * s.cost_round_trip / 2
                cash -= amount + cost_half
                open_pos.append({"symbol": r["symbol"], "entry_day": day, "entry_px": px, "units": amount / px,
                                 "stop": px * (1 - r["stop_pct"]), "target": px * (1 + r["target_pct"]),
                                 "held": 0, "last": px, "cost_half": cost_half})
                held.add(r["symbol"])
                free -= 1
    eq = pd.Series(equity, index=cal)
    daily = eq.pct_change().dropna()
    peak = eq.cummax()
    tr = pd.DataFrame(trades)
    return {"final_equity": float(eq.iloc[-1]), "return": float(eq.iloc[-1] / fund - 1),
            "max_drawdown": float(((eq - peak) / peak).min()),
            "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else float("nan"),
            "trades": int(len(tr)), "hit_rate": float((tr["ret"] > 0).mean()) if len(tr) else float("nan"),
            "avg_trade": float(tr["ret"].mean()) if len(tr) else float("nan"),
            "exits": tr["why"].value_counts().to_dict() if len(tr) else {}, "equity": eq}
