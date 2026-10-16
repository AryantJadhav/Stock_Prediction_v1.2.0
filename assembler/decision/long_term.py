"""Long-term (1-6 months) decision layer: monthly decisions, 3-month primary horizon.

Rows: the first trading day of every month x Branch B's stocks, 2021 -> now.
Features, all known at that day's close:
  fundamentals   point-in-time from stock_data.fundamentals (`available_from` <= date):
                 P/E, P/B, ROE, ROA, debt/equity, net margin, EBITDA margin, cash/assets,
                 revenue and profit growth vs the previous report, size (market cap)
  context        Branch B's 10-day forecast and Branch E's 21-day news risk, where they exist
  technicals     long-horizon indicators (the GA chooses among these each month)
Targets: 21 / 63 / 126-session forward return minus the universe median (63 decides).

Walk-forward from 2023-07: every month the GA re-picks indicators and XGBoost is refitted
on rows whose 3-month outcome had already ended, then scores that month's decision date.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest import simulate
from assembler.decision.ga import OvernightGA
from assembler.decision.market import build_panel, connect, forward_abnormal, read_bhavcopy
from assembler.decision.metrics import decile_spread, summary
from assembler.decision.settings import MODELS, OUT
from assembler.decision.xgb_layer import XGBoostDecisionLayer

FUNDAMENTALS = ("pe", "pb", "roe", "roa", "debt_equity", "net_margin", "ebitda_margin", "cash_assets",
                "revenue_growth", "profit_growth", "log_mcap")
CONTEXT = ("b_p10", "e_risk_21d")
LONG_INDICATORS = ("mom_21", "mom_63", "mom_126", "mom_250", "mom_12_1", "vol_63", "vol_250",
                   "dist_52w_high", "dist_52w_low", "dist_sma_200", "beta_250", "turnover_63",
                   "max_dd_250", "rsi_14_monthly")
SCORES = ("ga", "base_only", "all_ind", "mom_12_1_alone")


@dataclass(frozen=True)
class LongTerm:
    horizon: int = 63
    horizons_reported: tuple[int, ...] = (21, 63, 126)
    test_start: str = "2023-07-01"
    # XGBoost (smaller data than short-term: one row per stock per month)
    n_estimators: int = 300
    max_depth: int = 3
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 30.0
    seeds: tuple[int, ...] = (42, 43, 44)
    # GA, in MONTHS (one decision date per month)
    ga_window: int = 24
    ga_val: int = 6
    embargo: int = 3                     # a 3-month label must end before the held-out months start
    ga_population: int = 20
    ga_generations: int = 10
    ga_crossover: float = 0.8
    ga_mutation: float = 0.05
    ga_tournament: int = 3
    ga_penalty: float = 0.002
    # trading
    cost_round_trip: float = 0.0030
    max_positions: int = 20
    min_confidence: float = 0.55


LONG = LongTerm()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def long_indicators(p) -> dict[str, pd.DataFrame]:
    c, r = p.close, p.ret
    out = {f"mom_{n}": c / c.shift(n) - 1 for n in (21, 63, 126, 250)}
    out["mom_12_1"] = c.shift(21) / c.shift(250) - 1
    out["vol_63"] = r.rolling(63, min_periods=45).std()
    out["vol_250"] = r.rolling(250, min_periods=150).std()
    out["dist_52w_high"] = c / c.rolling(250, min_periods=120).max() - 1
    out["dist_52w_low"] = c / c.rolling(250, min_periods=120).min() - 1
    out["dist_sma_200"] = c / c.rolling(200, min_periods=150).mean() - 1
    mkt = r.mean(axis=1)
    cov = r.rolling(250, min_periods=150).cov(mkt)
    out["beta_250"] = cov.div(mkt.rolling(250, min_periods=150).var(), axis=0)
    out["turnover_63"] = np.log(p.turnover.rolling(63, min_periods=45).median())
    out["max_dd_250"] = c / c.rolling(250, min_periods=120).max() - 1
    out["max_dd_250"] = out["max_dd_250"].rolling(250, min_periods=120).min()
    d = c.diff(21)
    up, dn = d.clip(lower=0).rolling(6 * 21, min_periods=63).mean(), (-d.clip(upper=0)).rolling(6 * 21, min_periods=63).mean()
    out["rsi_14_monthly"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    tr = pd.concat([(p.high - p.low), (p.high - c.shift(1)).abs(), (p.low - c.shift(1)).abs()]).groupby(level=0).max()
    out["atr_raw"] = tr.rolling(14, min_periods=10).mean() / c
    return out


def fundamentals(cmap: dict, dates: pd.DatetimeIndex, close_actual: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time ratios: on each date, each metric's latest value with available_from <= date."""
    conn = connect()
    f = pd.read_sql("SELECT company_id, metric, fiscal_period_end, available_from, value FROM fundamentals", conn)
    conn.close()
    f["symbol"] = f["company_id"].astype(str).map(cmap)
    f = f.dropna(subset=["symbol", "value"])
    f["available_from"] = pd.to_datetime(f["available_from"])
    wide = (f.pivot_table(index=["symbol", "fiscal_period_end", "available_from"], columns="metric",
                          values="value", aggfunc="last").reset_index().sort_values(["symbol", "available_from"]))
    for col in ("Total Revenue", "Net Income"):
        wide[f"prev_{col}"] = wide.groupby("symbol")[col].shift(1)
    grid = pd.DataFrame([(d, s) for d in dates for s in close_actual.columns], columns=["date", "symbol"])
    grid = grid.sort_values("date")
    m = pd.merge_asof(grid, wide.sort_values("available_from"), left_on="date", right_on="available_from",
                      by="symbol", direction="backward")
    px = close_actual.stack().rename("px")
    m = m.merge(px, left_on=["date", "symbol"], right_index=True, how="left")
    sh = m["Ordinary Shares Number"]
    mcap = m["px"] * sh
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({
            "date": m["date"], "symbol": m["symbol"],
            "pe": mcap / m["Net Income"], "pb": mcap / m["Stockholders Equity"],
            "roe": m["Net Income"] / m["Stockholders Equity"], "roa": m["Net Income"] / m["Total Assets"],
            "debt_equity": m["Total Debt"] / m["Stockholders Equity"],
            "net_margin": m["Net Income"] / m["Total Revenue"], "ebitda_margin": m["EBITDA"] / m["Total Revenue"],
            "cash_assets": m["Cash And Cash Equivalents"] / m["Total Assets"],
            "revenue_growth": m["Total Revenue"] / m["prev_Total Revenue"] - 1,
            "profit_growth": (m["Net Income"] - m["prev_Net Income"]) / m["prev_Net Income"].abs(),
            "log_mcap": np.log(mcap)})
    num = out.columns.drop(["date", "symbol"])
    out[num] = out[num].replace([np.inf, -np.inf], np.nan)
    return out


def build(s: LongTerm = LONG) -> tuple[pd.DataFrame, object]:
    cmap = br.symbol_map()
    b = br.branch_b(cmap)
    universe = sorted(b["symbol"].unique())
    panel = build_panel(read_bhavcopy(universe))
    cal = panel.close.index
    month_first = pd.Series(cal, index=cal).groupby(cal.to_period("M")).first()
    dates = pd.DatetimeIndex(month_first.values)
    dates = dates[dates >= cal[260]]                    # a year of history for the indicators
    log(f"prices: {len(cal)} days; {len(dates)} monthly decision dates {dates.min().date()} -> {dates.max().date()}")

    rows = pd.DataFrame([(d, s_) for d in dates for s_ in universe], columns=["date", "symbol"])
    ind = long_indicators(panel)
    for name in (*LONG_INDICATORS, "atr_raw"):
        rows = rows.merge(ind[name].stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.merge(panel.close_actual.stack().rename("close_raw"), left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.merge(fundamentals(cmap, dates, panel.close_actual), on=["date", "symbol"], how="left")
    rows = rows.merge(b[["date", "symbol", "b_p10"]], on=["date", "symbol"], how="left")
    e = br.branch_e(cal)
    e21 = e.pivot(index="date", columns="symbol", values="e_risk").reindex(cal).rolling(21, min_periods=1).max()
    rows = rows.merge(e21.stack().rename("e_risk_21d"), left_on=["date", "symbol"], right_index=True, how="left")
    for h in s.horizons_reported:
        rows = rows.merge(forward_abnormal(panel, h, universe).stack().rename(f"fwd_{h}"),
                          left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.dropna(subset=["close_raw"])
    rank_cols = list(FUNDAMENTALS) + list(CONTEXT) + list(LONG_INDICATORS)
    rows["mom_12_1_raw"] = rows["mom_12_1"]
    rows[rank_cols] = rows.groupby("date")[rank_cols].rank(pct=True)
    rows["y"] = (rows[f"fwd_{s.horizon}"] > 0).astype(float).where(rows[f"fwd_{s.horizon}"].notna())
    log(f"rows: {len(rows):,}; fundamentals coverage {rows['roe'].notna().mean():.0%}, "
        f"B {rows['b_p10'].notna().mean():.0%}, E {rows['e_risk_21d'].notna().mean():.0%}")
    return rows.sort_values(["date", "symbol"]).reset_index(drop=True), panel


def ic_series(pred: pd.DataFrame, score: str, h: int) -> pd.Series:
    df = pred[["date", score, f"fwd_{h}"]].dropna()
    df = df[df.groupby("date")[score].transform("size") >= 20]
    return df.groupby("date").apply(lambda g: g[score].rank().corr(g[f"fwd_{h}"].rank()), include_groups=False)


def run(s: LongTerm = LONG, out: Path = OUT / "long_term", models: Path = MODELS / "long_term") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows, panel = build(s)
    cal = panel.close.index
    pos = {d: i for i, d in enumerate(cal)}
    base = [c for c in (*FUNDAMENTALS, *CONTEXT) if rows[c].notna().any()]
    inds = list(LONG_INDICATORS)
    target = f"fwd_{s.horizon}"
    labelled = rows.dropna(subset=["y"])
    test_dates = np.sort(labelled.loc[labelled["date"] >= s.test_start, "date"].unique())
    preds, ga_log = [], []
    for j, d in enumerate(test_dates):
        d = pd.Timestamp(d)
        cutoff = cal[pos[d] - s.horizon - 1]
        hist = labelled[labelled["date"] <= cutoff]
        ga = OvernightGA(base, inds, s, seed=j).run(hist, target)
        test = rows[rows["date"] == d].copy()
        y = hist["y"].to_numpy()
        for name, feats in (("ga", base + ga["indicators"]), ("base_only", base), ("all_ind", base + inds)):
            test[name] = XGBoostDecisionLayer(feats, s).fit(hist, y).predict(test)
        test["mom_12_1_alone"] = test["mom_12_1"]
        preds.append(test)
        ga_log.append({"date": str(d.date()), "train_until": str(cutoff.date()), **ga})
        log(f"{d.date()}: trained on {hist['date'].nunique()} months up to {cutoff.date()}, "
            f"GA kept {len(ga['indicators'])}/{len(inds)} ({', '.join(ga['indicators'][:4])}{'...' if len(ga['indicators']) > 4 else ''})")
    pred = pd.concat(preds, ignore_index=True)

    adj = math.sqrt(s.horizon / 21)           # monthly decisions, 3-month outcomes overlap
    res = {"ic": {f"h{h}": {k: summary(ic_series(pred, k, h).to_numpy(), 1) for k in SCORES} for h in s.horizons_reported}}
    for h in res["ic"]:
        for k in SCORES:
            v = res["ic"][h][k]
            hh = int(h[1:])
            v["t_overlap_adjusted"] = v["t_overlap_adjusted"] / math.sqrt(max(hh / 21, 1)) if np.isfinite(v["t_overlap_adjusted"]) else v["t_overlap_adjusted"]
    res["spread"] = {k: decile_spread(pred[k], pred[target], pred["date"], s.cost_round_trip) for k in SCORES}
    diff = (ic_series(pred, "ga", s.horizon) - ic_series(pred, "mom_12_1_alone", s.horizon)).dropna()
    gain_t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) / adj)

    sig = pred.assign(S=pred["ga"], e_risk_5d=pred["e_risk_21d"])   # fuzzy reads news risk from `e_risk_5d`
    t_end = min(pd.Timestamp(test_dates[-1]) + pd.Timedelta(days=95), cal[-1])
    sims = {"fuzzy": simulate(sig, panel, test_dates[0], t_end, "fuzzy", s, period="long"),
            "fixed": simulate(sig, panel, test_dates[0], t_end, "fixed", s, period="long")}
    mkt = panel.ret.mean(axis=1).fillna(0)
    mkt = (1 + mkt[(mkt.index >= test_dates[0]) & (mkt.index <= t_end)]).cumprod()
    port = {k: {m: v for m, v in r.items() if m != "equity"} for k, r in sims.items()}
    port["market_equal_weight"] = {"return": float(mkt.iloc[-1] - 1),
                                   "max_drawdown": float(((mkt - mkt.cummax()) / mkt.cummax()).min())}

    calmar = lambda x: x["return"] / abs(x["max_drawdown"]) if x["max_drawdown"] < 0 else float("inf")
    ic = res["ic"][f"h{s.horizon}"]
    gate = {"L1_beats_momentum": bool(diff.mean() >= 0.01 and gain_t >= 2.0),
            "L2_ga_adds_value": bool(ic["ga"]["ic"] - ic["base_only"]["ic"] >= 0.005),
            "L3_profitable_after_costs": bool(res["spread"]["ga"]["top_net_of_costs"] > 0 and port["fuzzy"]["return"] > 0),
            "L4_fuzzy_beats_fixed_size": bool(calmar(port["fuzzy"]) >= calmar(port["fixed"]))}
    gate["verdict"] = "PASS" if (gate["L1_beats_momentum"] and gate["L3_profitable_after_costs"]
                                 and gate["L4_fuzzy_beats_fixed_size"]) else "FAIL"
    gate["deploy_ga"] = gate["L2_ga_adds_value"]
    results = {"rows": len(rows), "test_months": len(test_dates), "base_features": base,
               "ic_gain_vs_momentum": float(diff.mean()), "ic_gain_t": gain_t, "portfolio": port, "gate": gate,
               **res, "ga_runs": ga_log}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    pred.to_parquet(out / "predictions.parquet", index=False)

    models.mkdir(parents=True, exist_ok=True)
    last = labelled[labelled["date"] <= cal[-s.horizon - 2]]
    ga = OvernightGA(base, inds, s, seed=7).run(last, target)
    feats = base + (ga["indicators"] if gate["deploy_ga"] else inds)
    layer = XGBoostDecisionLayer(feats, s).fit(last, last["y"].to_numpy())
    for seed, m in zip(s.seeds, layer.models):
        m.save_model(models / f"xgb_seed{seed}.json")
    (models / "model_meta.json").write_text(json.dumps({
        "features": feats, "ga_indicators": ga["indicators"], "uses_ga": gate["deploy_ga"], "horizon": s.horizon,
        "trained_until": str(pd.Timestamp(last["date"].max()).date()), "importance": layer.importance(),
        "gate_verdict": gate["verdict"], "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), newline="\n")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(models.iterdir()) if p.name != "CHECKSUMS.sha256"]
    (models / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    log(f"GATE {gate['verdict']}: {json.dumps({k: v for k, v in gate.items() if k != 'verdict'})}")
    return results
