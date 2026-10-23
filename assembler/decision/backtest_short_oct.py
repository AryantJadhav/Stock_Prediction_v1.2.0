"""Intraday short sales on the October 2026 replay: what the app's DOWN answers would have earned.

The same replay as `backtest_oct` (deployed models, the live loop's readers, Branch D / E scoring,
`build_rows` features, 5-19 October 2026), with the intraday sizing the live loop now uses
(`fuzzy.size_both_sides`): a buy when S >= 0.55, a short sale when S <= 0.45. For each prediction it
reports how often a short call was right and how a Rs 1 lakh account would have done buying only,
short selling only, and doing both -- with no trading costs and with 0.10 % per round trip.

    python -m assembler.decision.backtest_short_oct          # 5, 15 and 45 minutes
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest_oct import (AVOID, ART, END, FUND, START, account, log, news_scores, read_minutes,
                                             verify_models)
from assembler.decision.fuzzy import size_both_sides
from assembler.decision.intraday_live import branch_d_scores
from assembler.decision.intraday_multi import HORIZONS, build_rows
from assembler.decision.live import load_models, score
from assembler.decision.settings import MODELS, OUT

COSTS = {"no_cost": 0.0, "with_cost": 0.0010}
BOOKS = ("long", "short", "both")


def run_horizon(name: str, minutes: pd.DataFrame, d: pd.DataFrame, e: pd.DataFrame) -> dict:
    h = HORIZONS[name]
    rows, p = build_rows(minutes, h, d, e, with_target=True)
    per_day = rows.groupby("session")["symbol"].nunique()
    sessions = per_day[(per_day >= 200) & (per_day.index >= START) & (per_day.index <= END)]
    rows = rows[rows["session"].isin(sessions.index)].copy()
    models, meta = load_models(MODELS / f"intraday_{name}")
    rows["S"] = score(models, meta["features"], rows)
    fa = p.close.shift(-h.horizon) / p.close - 1
    same = pd.Series(p.close.index.normalize(), index=p.close.index)
    fa = fa.where(pd.Series(same.shift(-h.horizon).to_numpy() == same.to_numpy(), index=same.index), axis=0)
    rows = rows.merge(fa.stack().rename("fwd_abs"), left_on=["date", "symbol"], right_index=True, how="left")
    sized = size_both_sides(rows, FUND, "intraday", h.min_confidence)
    no_trade = (sized["side"] == "none") | (sized["bars_left"] < h.horizon) | sized["stop_price"].isna()
    sized.loc[no_trade, ["fraction", "amount"]] = 0.0
    sized.loc[no_trade, "shares"] = 0
    trades = sized[sized["shares"] > 0]

    a = sized.dropna(subset=["fwd_abs"])
    down = a[a["S"] <= AVOID]
    res = {"prediction": name, "sessions": int(len(sessions)),
           "down_calls": int(len(down)), "down_right": float((down["fwd_abs"] < 0).mean()) if len(down) else None,
           "base_rate_down": float((a["fwd_abs"] < 0).mean()),
           "suggested": {"buys": int((trades["side"] == "long").sum()), "short_sales": int((trades["side"] == "short").sum())},
           "accounts": {}}
    for cost_name, cost in COSTS.items():
        for book in BOOKS:
            picks = trades if book == "both" else trades[trades["side"] == book]
            summary, tr, _ = account(picks, p, h, cost=cost)
            if len(tr):
                summary["by_side"] = {s: {"trades": int(len(g)), "pnl": float(g["pnl"].sum()),
                                          "winning": float((g["pnl"] > 0).mean())} for s, g in tr.groupby("side")}
            res["accounts"][f"{book}_{cost_name}"] = summary
    out = ART / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "shorts.json").write_text(json.dumps(res, indent=2, default=float), newline="\n")
    acc = res["accounts"]
    log(f"{name}: DOWN right {res['down_right']:.1%} vs base {res['base_rate_down']:.1%}; "
        + ", ".join(f"{k} Rs {v['final']:,.0f}" for k, v in acc.items()))
    return res


def main() -> None:
    log(f"models verified (trained until {verify_models()})")
    covered = sorted(set(pd.read_parquet(OUT / "live" / "long_term_latest.parquet", columns=["symbol"])["symbol"]))
    minutes = read_minutes(covered)
    e = news_scores()
    cmap = br.symbol_map()
    d_by_tf, results = {}, {}
    for name in ("5m", "15m", "45m"):
        h = HORIZONS[name]
        if h.d_tf not in d_by_tf:
            d_by_tf[h.d_tf] = branch_d_scores(minutes, cmap, h.d_tf)
        results[name] = run_horizon(name, minutes, d_by_tf[h.d_tf], e)
    (ART / "shorts_summary.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    log("done")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
