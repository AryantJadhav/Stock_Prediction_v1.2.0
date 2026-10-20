"""Trade only the app's most confident calls (S >= 0.65) -- BACKTEST_65PLUS_PLAN.md.

Test A (clean): Aug-Sep walk-forward predictions of the gate run. Test B (optimistic): October,
deployed models, replayed as in backtest_oct. Same Rs 1 lakh account rules; thresholds 0.55 and
0.65; costs 0.10 % (judged), 0.05 % and 0.03 % (reported).

    python -m assembler.decision.backtest_65
"""
from __future__ import annotations

import json

import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest_oct import (END, FUND, START, account, branch_d_scores, log, news_scores,
                                             read_minutes, verify_models)
from assembler.decision.fuzzy import size_positions
from assembler.decision.intraday_multi import HORIZONS, Horizon, build_rows, historical_inputs
from assembler.decision.live import load_models, score
from assembler.decision.market import Panel
from assembler.decision.settings import MODELS, OUT

THRESHOLDS = (0.55, 0.65)
COSTS = (0.0010, 0.0005, 0.0003)
JUDGED_COST, RULE = 0.0010, 0.65
MIN_TRADES = 30
ART = OUT / "backtest_65plus"


def sized_rows(rows: pd.DataFrame, p: Panel, h: Horizon) -> pd.DataFrame:
    """The app's answer per (bar, stock) for a Rs 1 lakh fund, with the real absolute move after it."""
    fa = p.close.shift(-h.horizon) / p.close - 1
    day = pd.Series(p.close.index.normalize(), index=p.close.index)
    fa = fa.where(pd.Series(day.shift(-h.horizon).to_numpy() == day.to_numpy(), index=day.index), axis=0)
    rows = rows.drop(columns=["fwd_abs"], errors="ignore").merge(
        fa.stack().rename("fwd_abs"), left_on=["date", "symbol"], right_index=True, how="left")
    s = size_positions(rows, FUND, "intraday")
    s["tradeable"] = (s["bars_left"] >= h.horizon) & s["stop_price"].notna() & (s["shares"] > 0)
    return s


def evaluate(s: pd.DataFrame, p: Panel, h: Horizon, start, end, out_dir) -> dict:
    a = s.dropna(subset=["fwd_abs"])
    base = float((a["fwd_abs"] > 0).mean())
    res = {"sessions": int(s["session"].nunique()), "base_rate_up": base}
    for t in THRESHOLDS:
        calls = a[a["S"] >= t]
        r = {"calls": int(len(calls)), "up_accuracy": float((calls["fwd_abs"] > 0).mean()) if len(calls) else None}
        cand = s[(s["S"] >= t) & s["tradeable"]]
        for c in COSTS:
            summ, trades, eq = account(cand, p, h, start=start, end=end, cost=c)
            if len(trades):
                rets = trades["pnl"] / (trades["shares"] * trades["entry_px"])
                summ["avg_trade_after_cost"] = float(rets.mean())
            else:
                summ["avg_trade_after_cost"] = None
            summ["profit_before_costs"] = summ["profit"] + summ["costs_paid"]
            r[f"cost_{c * 100:.2f}%"] = summ
            if t == RULE and c == JUDGED_COST:
                trades.to_csv(out_dir / "trades_65_cost0.10.csv", index=False)
                eq.rename("account_value").to_csv(out_dir / "account_65_cost0.10.csv")
                r["per_day"] = [{"day": str(d.date()), "start": float(eq[eq.index < d].iloc[-1]) if (eq.index < d).any() else FUND,
                                 "end": float(eq[eq.index.normalize() == d].iloc[-1]),
                                 "trades": int((pd.to_datetime(trades["entry"]).dt.normalize() == d).sum()) if len(trades) else 0}
                                for d in sorted({x.normalize() for x in eq.index})]
        res[f"S>={t:.2f}"] = r
    return res


def period_a(name: str) -> tuple[pd.DataFrame, Panel]:
    """Aug-Sep: each session's walk-forward prediction from a model trained only on earlier sessions."""
    h = HORIZONS[name]
    minutes, d, e = historical_inputs(h)
    rows, p = build_rows(minutes, h, d, e)
    pred = pd.read_parquet(OUT / "intraday_multi" / name / "predictions.parquet", columns=["date", "symbol", "ga"])
    rows = rows.merge(pred.rename(columns={"ga": "S"}), on=["date", "symbol"], how="inner")
    return rows, p


def period_b(name: str, minutes: pd.DataFrame, d: pd.DataFrame, e: pd.DataFrame) -> tuple[pd.DataFrame, Panel]:
    """October: the deployed models, exactly as in backtest_oct."""
    h = HORIZONS[name]
    rows, p = build_rows(minutes, h, d, e, with_target=True)
    per_day = rows.groupby("session")["symbol"].nunique()
    keep = per_day[(per_day >= 200) & (per_day.index >= START) & (per_day.index <= END)].index
    rows = rows[rows["session"].isin(keep)].copy()
    models, meta = load_models(MODELS / f"intraday_{name}")
    rows["S"] = score(models, meta["features"], rows)
    return rows, p


def verdict(a: dict, b: dict) -> str:
    ra, rb = a[f"S>={RULE:.2f}"]["cost_0.10%"], b[f"S>={RULE:.2f}"]["cost_0.10%"]
    if min(ra["trades"], rb["trades"]) < MIN_TRADES:
        return "too few trades to judge"
    ok = all(r["final"] > FUND and (r["avg_trade_after_cost"] or -1) > 0 for r in (ra, rb))
    return "YES" if ok else "NO"


def main() -> None:
    log(f"models verified (trained until {verify_models()})")
    cmap = br.symbol_map()
    covered = sorted(set(pd.read_parquet(OUT / "live" / "long_term_latest.parquet", columns=["symbol"])["symbol"]))
    minutes = read_minutes(covered)
    e = news_scores()
    log(f"October bars: {len(minutes):,} minutes, {minutes['symbol'].nunique()} stocks; news {len(e):,}")
    d_by_tf, summary = {}, {}
    for name in ("5m", "15m", "45m"):
        h = HORIZONS[name]
        out = {}
        for label in ("A_aug_sep_clean", "B_october_optimistic"):
            if label.startswith("A"):
                rows, p = period_a(name)
                start, end = rows["session"].min(), rows["session"].max()
            else:
                if h.d_tf not in d_by_tf:
                    d_by_tf[h.d_tf] = branch_d_scores(minutes, cmap, h.d_tf)
                (rows, p), start, end = period_b(name, minutes, d_by_tf[h.d_tf], e), START, END
            d_out = ART / name / label
            d_out.mkdir(parents=True, exist_ok=True)
            s = sized_rows(rows, p, h)
            out[label] = evaluate(s, p, h, start, end, d_out)
            r65 = out[label][f"S>={RULE:.2f}"]
            acc = r65["up_accuracy"] if r65["up_accuracy"] is not None else float("nan")
            log(f"{name} {label}: >=0.65 calls {r65['calls']:,}, UP right {acc:.1%} "
                f"(chance {out[label]['base_rate_up']:.1%}); account Rs {r65['cost_0.10%']['final']:,.0f} "
                f"in {r65['cost_0.10%']['trades']} trades")
        out["verdict"] = verdict(out["A_aug_sep_clean"], out["B_october_optimistic"])
        (ART / name / "results.json").write_text(json.dumps(out, indent=2, default=float), newline="\n")
        summary[name] = out["verdict"]
        log(f"{name}: VERDICT {out['verdict']}")
    (ART / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    log("done")


if __name__ == "__main__":
    main()
