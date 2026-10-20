"""October 2026, Rs 1 lakh following the app's intraday suggested buys, with trading costs set to ZERO.

Owner's request: the same replay as backtest_oct (deployed models, the app's answers bar by bar,
Fuzzy Logic sizing, whole shares, stop / target / end-of-window exits) but without any cost --
to see what the predictions earn on their own. Not achievable in real trading.

    python -m assembler.decision.backtest_oct_nocost     # -> artifacts/backtest_oct_nocost/
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest_oct import (AVOID, BUY, END, FUND, START, account, accuracy, branch_d_scores, log,
                                             news_scores, read_minutes, verify_models)
from assembler.decision.fuzzy import size_positions
from assembler.decision.intraday_multi import HORIZONS, build_rows
from assembler.decision.live import load_models, score
from assembler.decision.settings import MODELS, OUT

ART = OUT / "backtest_oct_nocost"


def main() -> None:
    trained = verify_models()
    log(f"models verified (trained until {trained})")
    cmap = br.symbol_map()
    covered = sorted(set(pd.read_parquet(OUT / "live" / "long_term_latest.parquet", columns=["symbol"])["symbol"]))
    minutes = read_minutes(covered)
    e = news_scores()
    log(f"bars: {len(minutes):,} minutes, {minutes['symbol'].nunique()} stocks; news {len(e):,}")
    ART.mkdir(parents=True, exist_ok=True)
    d_by_tf, summary, all_trades = {}, {}, []
    for name in ("5m", "15m", "45m"):
        h = HORIZONS[name]
        if h.d_tf not in d_by_tf:
            d_by_tf[h.d_tf] = branch_d_scores(minutes, cmap, h.d_tf)
        rows, p = build_rows(minutes, h, d_by_tf[h.d_tf], e, with_target=True)
        per_day = rows.groupby("session")["symbol"].nunique()
        sessions = per_day[(per_day >= 200) & (per_day.index >= START) & (per_day.index <= END)]
        rows = rows[rows["session"].isin(sessions.index)].copy()
        models, meta = load_models(MODELS / f"intraday_{name}")
        rows["S"] = score(models, meta["features"], rows)
        rows["direction"] = np.where(rows["S"] >= BUY, "UP", np.where(rows["S"] <= AVOID, "DOWN", "NEUTRAL"))
        fa = p.close.shift(-h.horizon) / p.close - 1
        day = pd.Series(p.close.index.normalize(), index=p.close.index)
        fa = fa.where(pd.Series(day.shift(-h.horizon).to_numpy() == day.to_numpy(), index=day.index), axis=0)
        rows = rows.merge(fa.stack().rename("fwd_abs"), left_on=["date", "symbol"], right_index=True, how="left")
        sized = size_positions(rows, FUND, "intraday")
        buy = (sized["S"] >= h.min_confidence) & (sized["bars_left"] >= h.horizon) & sized["stop_price"].notna() & (sized["shares"] > 0)
        acct, trades, eq = account(sized[buy], p, h, cost=0.0)
        a = sized.dropna(subset=["fwd_abs"]).copy()
        a["went_up"], a["went_down"] = a["fwd_abs"] > 0, a["fwd_abs"] < 0
        summary[name] = {"account": acct, "accuracy": accuracy(a, h),
                         "stocks_per_day": {str(k.date()): int(v) for k, v in sessions.items()}}
        all_trades.append(trades.assign(prediction=name))
        log(f"{name}: Rs 1 lakh -> Rs {acct['final']:,.0f} ({acct['trades']} trades, {acct['winning_trades']:.0%} winning)")
    pd.concat(all_trades, ignore_index=True).to_csv(ART / "trades.csv", index=False)
    (ART / "summary.json").write_text(json.dumps(summary, indent=2, default=float), newline="\n")
    log("done")


if __name__ == "__main__":
    main()
