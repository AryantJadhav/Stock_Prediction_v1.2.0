"""Intraday decision layer: every 15-minute bar, will the stock beat the market over the
next 4 bars (one hour) within the same session? No position is held overnight.

Data: the live 1-minute capture (stock_market_new_data, 2026-07-27 on) -- the only period
none of the intraday branch models was trained on.
Inputs at the close of bar t:
  Branch A   each company's own 15m model (p_BEARISH / p_NEUTRAL / p_BULLISH), scored by
             branch-a/score_live.py with Branch A's own feature code
  Branch D   the v2 15m relational model's score and within-bar percentile
             (branch-d/test_new_data.py)
  Branch E   the highest news-risk score among the company's announcements published
             since the previous close and before this bar's close
  indicators technical indicators on 15m bars (the GA chooses each night), time of day,
             return since the open
Walk-forward by session: before each test session ("overnight") the GA re-picks
indicators and XGBoost is refitted on all earlier sessions (their labels ended inside
their own session, so nothing from the future is used).
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest import simulate
from assembler.decision.ga import OvernightGA
from assembler.decision.market import Panel, indicators
from assembler.decision.metrics import decile_spread, summary
from assembler.decision.settings import MODELS, OUT, REPO
from assembler.decision.xgb_layer import XGBoostDecisionLayer

A_SCORES = REPO / "branch-a" / "artifacts" / "live_scores" / "15m"
D_SCORES = REPO / "branch-d" / "artifacts" / "new_data_test" / "scores_15m.parquet"
LIVE_DB = "stock_market_new_data"
ALIASES = {"BAJAJ-AUTO": "bajajauto", "NAM-INDIA": "namindia", "M&M": "mm", "M&MFIN": "mmfin"}
BRANCH = ("a_bull", "a_bear", "a_edge", "d_score", "d_pct", "e_risk_today")
INTRA_IND = ("mom_5", "mom_10", "mom_20", "mom_60", "rev_1", "vol_20", "vol_60", "rsi_14", "macd_hist",
             "bb_pctb_20", "atr_pct_14", "dist_sma_20", "dist_sma_50", "volume_z_20", "range_pct",
             "bar_of_day", "ret_since_open")
SCORES = ("ga", "branch_only", "all_ind", "a_alone", "d_alone")


@dataclass(frozen=True)
class Intraday:
    horizon: int = 4                     # bars of 15 minutes
    bar: str = "15min"
    first_test_session: int = 10         # sessions 1-9: warm-up and first training data
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 50.0
    seeds: tuple[int, ...] = (42, 43, 44)
    ga_window: int = 150                 # bars (about 6 sessions)
    ga_val: int = 50                     # newest 2 sessions held out
    embargo: int = 4                     # bars between fit and held-out labels
    ga_population: int = 20
    ga_generations: int = 10
    ga_crossover: float = 0.8
    ga_mutation: float = 0.05
    ga_tournament: int = 3
    ga_penalty: float = 0.002
    cost_round_trip: float = 0.0010      # intraday: STT on the sell side + charges
    max_positions: int = 20
    min_confidence: float = 0.55


INTRA = Intraday()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_live(symbols: list[str], cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    from assembler.decision.market import connect
    conn = connect()
    cur = conn.cursor()
    cur.execute(f"USE `{LIVE_DB}`")
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (LIVE_DB,))
    tables = {r[0] for r in cur.fetchall()}
    parts = []
    for sym in symbols:
        for name in (ALIASES.get(sym), sym.lower(), re.sub(r"[^a-z0-9]", "", sym.lower())):
            if name and name in tables:
                cur.execute(f"SELECT `date`, `open`, `high`, `low`, `close`, `volume` FROM `{name}`")
                f = pd.DataFrame(cur.fetchall(), columns=["ts", "open", "high", "low", "close", "volume"])
                if len(f):
                    f["symbol"] = sym
                    parts.append(f)
                break
    conn.close()
    m = pd.concat(parts, ignore_index=True)
    m["minute"] = pd.to_datetime(m.pop("ts")).dt.floor("min")
    for c in ("open", "high", "low", "close", "volume"):
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(np.float32)
    m = m.dropna().drop_duplicates(["symbol", "minute"], keep="last")
    cache.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(cache, index=False)
    return m


def bars_panel(minutes: pd.DataFrame, rule: str) -> Panel:
    """15-minute bars anchored at 09:15 inside each session (no bar spans two days)."""
    m = minutes[(minutes["volume"] > 0) & (minutes["close"] > 0)].set_index("minute").sort_index()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = {k: {} for k in agg}
    for sym, g in m.groupby("symbol"):
        days = [d.resample(rule, origin="start_day", offset="9h15min", label="left", closed="left").agg(agg).dropna()
                for _, d in g.groupby(g.index.normalize())]
        b = pd.concat(days)
        for k in agg:
            out[k][sym] = b[k]
    wide = {k: pd.DataFrame(v).sort_index() for k, v in out.items()}
    close = wide["close"]
    day = close.index.normalize()
    ret = close.pct_change()
    ret[np.r_[True, day[1:] != day[:-1]]] = np.nan          # no return across the overnight gap
    return Panel(close=close, high=wide["high"], low=wide["low"], open=wide["open"], volume=wide["volume"],
                 turnover=wide["volume"] * close, ret=ret, close_actual=close)


def build(s: Intraday = INTRA, out: Path = OUT / "intraday") -> tuple[pd.DataFrame, Panel]:
    cmap = br.symbol_map()
    universe = sorted(set(cmap.values()))
    minutes = read_live(universe, out / "minutes.parquet")
    p = bars_panel(minutes, s.bar)
    cal = p.close.index
    day = pd.Series(cal.normalize(), index=cal)
    sessions = pd.DatetimeIndex(sorted(day.unique()))
    per_day = p.close.notna().sum(axis=1).groupby(day.values).median()
    sessions = sessions[per_day.reindex(sessions).to_numpy() >= 200]
    log(f"live bars: {len(cal)} bars, {len(sessions)} full sessions {sessions.min().date()} -> {sessions.max().date()}, "
        f"{p.close.shape[1]} stocks")

    ind = indicators(p)
    bar_no = pd.Series(cal, index=cal).groupby(day.values).cumcount()
    ind["bar_of_day"] = pd.DataFrame(np.repeat(bar_no.to_numpy()[:, None], p.close.shape[1], 1), index=cal, columns=p.close.columns)
    first_open = p.open.groupby(day.values).transform("first")
    ind["ret_since_open"] = p.close / first_open - 1
    tr = pd.concat([(p.high - p.low), (p.high - p.close.shift(1)).abs(), (p.low - p.close.shift(1)).abs()]).groupby(level=0).max()
    atr_h = tr.rolling(14, min_periods=10).mean() / p.close * math.sqrt(s.horizon)   # range expected over the horizon

    fwd = p.close.shift(-s.horizon) / p.close - 1
    same_day = pd.Series(day.shift(-s.horizon).to_numpy() == day.to_numpy(), index=cal)
    fwd = fwd.where(same_day, axis=0)
    fwd_ab = fwd.sub(fwd.median(axis=1), axis=0)
    bars_left = pd.Series(cal, index=cal).groupby(day.values).cumcount(ascending=False)

    rows = fwd_ab.stack().rename("fwd").reset_index()
    rows.columns = ["date", "symbol", "fwd"]
    rows = rows[rows["date"].dt.normalize().isin(sessions)]
    for name in INTRA_IND:
        rows = rows.merge(ind[name].stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    for name, frame in (("atr_raw", atr_h), ("close_raw", p.close)):
        rows = rows.merge(frame.stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    rows["bars_left"] = rows["date"].map(bars_left)

    a = pd.concat([pd.read_csv(f).assign(symbol=Path(f).stem) for f in glob.glob(str(A_SCORES / "*.csv"))
                   if not Path(f).name.startswith("_")], ignore_index=True)
    a["date"] = pd.to_datetime(a["timestamp"])
    a = a.rename(columns={"p_BULLISH": "a_bull", "p_BEARISH": "a_bear"}).assign(a_edge=lambda d: d["a_bull"] - d["a_bear"])
    rows = rows.merge(a[["date", "symbol", "a_bull", "a_bear", "a_edge"]], on=["date", "symbol"], how="left")
    d = pd.read_parquet(D_SCORES, columns=["timestamp", "company_id", "p", "percentile"])
    d["symbol"] = d["company_id"].astype(str).map(cmap)
    d = d.rename(columns={"timestamp": "date", "p": "d_score", "percentile": "d_pct"})
    rows = rows.merge(d[["date", "symbol", "d_score", "d_pct"]], on=["date", "symbol"], how="left")

    e = pd.read_parquet(br.E_SCORES, columns=["symbol", "published", "score_combo"])
    e["published"] = pd.to_datetime(e["published"])
    rows["bar_end"] = rows["date"] + pd.Timedelta(minutes=15)
    rows["since"] = rows["date"].dt.normalize() - pd.Timedelta(hours=8, minutes=30)    # previous day's 15:30
    rows = rows.sort_values("bar_end")
    e = e.sort_values("published")
    rows = pd.merge_asof(rows, e.rename(columns={"published": "bar_end_e"}), left_on="bar_end",
                         right_on="bar_end_e", by="symbol", direction="backward")
    rows["e_risk_today"] = rows["score_combo"].where(rows["bar_end_e"] > rows["since"], 0.0)
    rows = rows.drop(columns=["bar_end", "since", "bar_end_e", "score_combo"])

    feats = list(BRANCH) + list(INTRA_IND)
    rows[[f"{c}_raw" for c in ("a_edge", "d_pct")]] = rows[["a_edge", "d_pct"]]
    rows[feats] = rows.groupby("date")[feats].rank(pct=True)
    rows = rows.dropna(subset=["fwd"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    rows["y"] = (rows["fwd"] > 0).astype(int)
    rows["session"] = rows["date"].dt.normalize()
    rows["e_risk_5d"] = rows["e_risk_today"]       # the fuzzy controller reads news risk from this column
    log(f"rows: {len(rows):,}; coverage A {rows['a_bull'].notna().mean():.0%}, D {rows['d_score'].notna().mean():.0%}")
    return rows, p


def ic_series(pred, score):
    df = pred[["date", score, "fwd"]].dropna()
    df = df[df.groupby("date")[score].transform("size") >= 20]
    return df.groupby("date").apply(lambda g: g[score].rank().corr(g["fwd"].rank()), include_groups=False)


def run(s: Intraday = INTRA, out: Path = OUT / "intraday", models: Path = MODELS / "intraday") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows, panel = build(s, out)
    sessions = np.sort(rows["session"].unique())
    base = [c for c in BRANCH if rows[c].notna().any()]
    inds = list(INTRA_IND)
    preds, ga_log = [], []
    for k in range(s.first_test_session - 1, len(sessions)):
        sess = pd.Timestamp(sessions[k])
        hist = rows[rows["session"] < sess]
        ga = OvernightGA(base, inds, s, seed=k).run(hist, "fwd")
        test = rows[rows["session"] == sess].copy()
        y = hist["y"].to_numpy()
        for name, feats in (("ga", base + ga["indicators"]), ("branch_only", base), ("all_ind", base + inds)):
            test[name] = XGBoostDecisionLayer(feats, s).fit(hist, y).predict(test)
        preds.append(test)
        ga_log.append({"session": str(sess.date()), "train_sessions": int(hist["session"].nunique()), **ga})
        log(f"{sess.date()}: trained on {hist['session'].nunique()} sessions, GA kept {len(ga['indicators'])}/{len(inds)} "
            f"({', '.join(ga['indicators'][:4])}{'...' if len(ga['indicators']) > 4 else ''})")
    pred = pd.concat(preds, ignore_index=True)
    pred["a_alone"], pred["d_alone"] = pred["a_edge_raw"], pred["d_pct_raw"]

    adj = math.sqrt(s.horizon)
    ic = {k: summary(ic_series(pred, k).to_numpy(), s.horizon) for k in SCORES}
    spread = {k: decile_spread(pred[k], pred["fwd"], pred["date"], s.cost_round_trip) for k in SCORES}
    best_single = max(("a_alone", "d_alone"), key=lambda k: ic[k]["ic"] if np.isfinite(ic[k]["ic"]) else -1)
    diff = (ic_series(pred, "ga") - ic_series(pred, best_single)).dropna()
    gain_t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) / adj)

    sig = pred[pred["bars_left"] > s.horizon].assign(S=lambda d_: d_["ga"])   # never carry a trade overnight
    start, end = pred["date"].min(), pred["date"].max()
    sims = {m: simulate(sig, panel, start, end, m, s, period="intraday") for m in ("fuzzy", "fixed")}
    port = {k: {m: v for m, v in r.items() if m != "equity"} for k, r in sims.items()}
    calmar = lambda x: x["return"] / abs(x["max_drawdown"]) if x["max_drawdown"] < 0 else float("inf")
    gate = {"I1_beats_best_single_branch": bool(diff.mean() >= 0.005 and gain_t >= 2.0),
            "I2_ga_adds_value": bool(ic["ga"]["ic"] - ic["branch_only"]["ic"] >= 0.003),
            "I3_profitable_after_costs": bool(spread["ga"]["top_net_of_costs"] > 0 and port["fuzzy"]["return"] > 0),
            "I4_fuzzy_beats_fixed_size": bool(calmar(port["fuzzy"]) >= calmar(port["fixed"]))}
    gate["verdict"] = "PASS" if (gate["I1_beats_best_single_branch"] and gate["I3_profitable_after_costs"]
                                 and gate["I4_fuzzy_beats_fixed_size"]) else "FAIL"
    gate["deploy_ga"] = gate["I2_ga_adds_value"]
    results = {"rows": len(rows), "test_sessions": len(preds), "base_features": base, "best_single_branch": best_single,
               "ic": ic, "ic_gain_vs_best_single": float(diff.mean()), "ic_gain_t": gain_t, "spread": spread,
               "portfolio": port, "gate": gate, "ga_runs": ga_log}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    pred.to_parquet(out / "predictions.parquet", index=False)

    models.mkdir(parents=True, exist_ok=True)
    ga = OvernightGA(base, inds, s, seed=7).run(rows, "fwd")
    feats = base + (ga["indicators"] if gate["deploy_ga"] else inds)
    layer = XGBoostDecisionLayer(feats, s).fit(rows, rows["y"].to_numpy())
    for seed, m in zip(s.seeds, layer.models):
        m.save_model(models / f"xgb_seed{seed}.json")
    (models / "model_meta.json").write_text(json.dumps({
        "features": feats, "ga_indicators": ga["indicators"], "uses_ga": gate["deploy_ga"], "horizon_bars": s.horizon,
        "bar": s.bar, "trained_until": str(pd.Timestamp(rows["date"].max())), "importance": layer.importance(),
        "gate_verdict": gate["verdict"], "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), newline="\n")
    sums = [f"{hashlib.sha256(p_.read_bytes()).hexdigest()}  {p_.name}" for p_ in sorted(models.iterdir()) if p_.name != "CHECKSUMS.sha256"]
    (models / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    log(f"GATE {gate['verdict']}: {json.dumps({k: v for k, v in gate.items() if k != 'verdict'})}")
    return results
