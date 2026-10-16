"""Intraday decision layer for three horizons: the next 5, 15 and 45 minutes.

  5m   5-minute bars, predict 1 bar ahead          (Branch D's 5m model as input)
  15m  15-minute bars, predict 1 bar ahead         (Branch D's 15m model)
  45m  15-minute bars, predict 3 bars ahead        (Branch D's 15m model; updates every 15 minutes)

Question at the close of each bar: will the stock beat the bar's cross-sectional median over
the horizon, inside the same session? No position is carried overnight.

Inputs (all known at the bar's close): Branch D's score and within-bar percentile for that bar
size, Branch E's news risk (latest announcement since the previous close, as in `intraday`),
and 17 intraday technical indicators that the overnight GA chooses among. Branch A is left out:
the live loop runs without it (35 minutes per run, no skill on unseen data), so training
without it keeps training and live inputs the same.

The SAME feature builder (`build_rows`) is used for the walk-forward test and for live
decisions (`intraday_live`), so the model never sees features computed two different ways.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.backtest import simulate
from assembler.decision.ga import OvernightGA
from assembler.decision.intraday import INTRA_IND, bars_panel, read_live
from assembler.decision.market import Panel, indicators
from assembler.decision.metrics import decile_spread, summary
from assembler.decision.settings import MODELS, OUT, REPO
from assembler.decision.xgb_layer import XGBoostDecisionLayer

D_SCORES = REPO / "branch-d" / "artifacts" / "new_data_test"
BRANCH_M = ("d_score", "d_pct", "e_risk_today")
SESSION_OPEN = pd.Timedelta(hours=9, minutes=15)
SESSION_MINUTES = 375                       # 09:15 -> 15:30


@dataclass(frozen=True)
class Horizon:
    name: str
    bar: str                                # pandas rule for the bar size
    bar_minutes: int
    horizon: int                            # bars ahead
    d_tf: str                               # which Branch D model feeds it
    first_test_session: int = 10
    ga_every_sessions: int = 1              # the GA re-runs before every N-th test session
    ga_sessions: int = 6                    # GA looks at this many past sessions ...
    ga_val_sessions: int = 2                # ... and holds out the newest of them
    # XGBoost
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 50.0
    seeds: tuple[int, ...] = (42, 43, 44)
    # GA
    ga_population: int = 20
    ga_generations: int = 10
    ga_crossover: float = 0.8
    ga_mutation: float = 0.05
    ga_tournament: int = 3
    ga_penalty: float = 0.002
    # trading
    cost_round_trip: float = 0.0010
    max_positions: int = 20
    min_confidence: float = 0.55

    @property
    def bars_per_session(self) -> int:
        return SESSION_MINUTES // self.bar_minutes

    # Fields the shared GA / XGBoost / backtest code reads (they count "dates", i.e. bars here).
    @property
    def ga_window(self) -> int:
        return self.ga_sessions * self.bars_per_session

    @property
    def ga_val(self) -> int:
        return self.ga_val_sessions * self.bars_per_session

    @property
    def embargo(self) -> int:
        return self.horizon


HORIZONS = {
    "5m": Horizon("5m", "5min", 5, 1, "5m", ga_every_sessions=3, ga_sessions=4, ga_val_sessions=1,
                  ga_population=12, ga_generations=8),
    "15m": Horizon("15m", "15min", 15, 1, "15m"),
    "45m": Horizon("45m", "15min", 15, 3, "15m"),
}
SCORES = ("ga", "branch_only", "all_ind", "d_alone")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bars_left(stamps: pd.Series, h: Horizon) -> pd.Series:
    """Bars still to come in the session after this one (the last bar of the day has 0)."""
    since_open = (stamps - stamps.dt.normalize() - SESSION_OPEN) // pd.Timedelta(minutes=h.bar_minutes)
    return (h.bars_per_session - 1 - since_open).astype(int)


def build_rows(minutes: pd.DataFrame, h: Horizon, d: pd.DataFrame, e: pd.DataFrame,
               only_day: pd.Timestamp | None = None, with_target: bool = True) -> tuple[pd.DataFrame, Panel]:
    """Feature rows per (bar, stock) -- shared by the walk-forward test and live decisions.

    `d`: date, symbol, d_score, d_pct (Branch D at this bar size). `e`: symbol, published, risk.
    """
    p = bars_panel(minutes, h.bar)
    cal = p.close.index
    day = pd.Series(cal.normalize(), index=cal)
    ind = indicators(p)
    bar_no = pd.Series(cal, index=cal).groupby(day.values).cumcount()
    ind["bar_of_day"] = pd.DataFrame(np.repeat(bar_no.to_numpy()[:, None], p.close.shape[1], 1), index=cal,
                                     columns=p.close.columns)
    ind["ret_since_open"] = p.close / p.open.groupby(day.values).transform("first") - 1
    tr = pd.concat([(p.high - p.low), (p.high - p.close.shift(1)).abs(), (p.low - p.close.shift(1)).abs()]).groupby(level=0).max()
    # each stock's OWN last 14 bars (a stock recorded only part of a day must not lose its ATR)
    atr = tr.where(p.close.notna()).apply(lambda col: col.dropna().rolling(14, min_periods=10).mean())
    atr_h = atr.reindex(index=tr.index).ffill(limit=2) / p.close * math.sqrt(h.horizon)

    stamps = cal if only_day is None else cal[cal.normalize() == only_day]
    rows = p.close.reindex(stamps).stack().rename("close_raw").reset_index()
    rows.columns = ["date", "symbol", "close_raw"]
    for name in INTRA_IND:
        rows = rows.merge(ind[name].stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.merge(atr_h.stack().rename("atr_raw"), left_on=["date", "symbol"], right_index=True, how="left")
    rows["bars_left"] = bars_left(rows["date"], h)
    if with_target:
        fwd = p.close.shift(-h.horizon) / p.close - 1
        same_day = pd.Series(day.shift(-h.horizon).to_numpy() == day.to_numpy(), index=cal)
        fwd = fwd.where(same_day, axis=0)
        rows = rows.merge(fwd.sub(fwd.median(axis=1), axis=0).stack().rename("fwd"),
                          left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.merge(d[["date", "symbol", "d_score", "d_pct"]], on=["date", "symbol"], how="left")

    # news risk: the latest announcement before the bar's close, if after the previous day's 15:30
    rows["bar_end"] = rows["date"] + pd.Timedelta(minutes=h.bar_minutes)
    rows["since"] = rows["date"].dt.normalize() - pd.Timedelta(hours=8, minutes=30)
    ee = e[["symbol", "published", "risk"]].sort_values("published").rename(columns={"published": "pub"})
    rows = pd.merge_asof(rows.sort_values("bar_end"), ee, left_on="bar_end", right_on="pub", by="symbol",
                         direction="backward")
    rows["e_risk_today"] = rows["risk"].where(rows["pub"] > rows["since"], 0.0).fillna(0.0)
    rows = rows.drop(columns=["bar_end", "since", "pub", "risk"])

    feats = list(BRANCH_M) + list(INTRA_IND)
    rows["d_pct_raw"] = rows["d_pct"]
    rows["e_risk_5d"] = rows["e_risk_today"]          # RAW news risk (0-1) for the fuzzy controller
    rows[feats] = rows.groupby("date")[feats].rank(pct=True)
    rows["session"] = rows["date"].dt.normalize()
    return rows.sort_values(["date", "symbol"]).reset_index(drop=True), p


def historical_inputs(h: Horizon) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cmap = br.symbol_map()
    minutes = read_live(sorted(set(cmap.values())), OUT / "intraday" / "minutes.parquet")
    d = pd.read_parquet(D_SCORES / f"scores_{h.d_tf}.parquet", columns=["timestamp", "company_id", "p", "percentile"])
    d["symbol"] = d["company_id"].astype(str).map(cmap)
    d = d.rename(columns={"timestamp": "date", "p": "d_score", "percentile": "d_pct"})
    e = pd.read_parquet(br.E_SCORES, columns=["symbol", "published", "score_combo"]).rename(columns={"score_combo": "risk"})
    e["published"] = pd.to_datetime(e["published"])
    return minutes, d, e


def ic_series(pred: pd.DataFrame, score: str) -> pd.Series:
    df = pred[["date", score, "fwd"]].dropna()
    df = df[df.groupby("date")[score].transform("size") >= 20]
    return df.groupby("date").apply(lambda g: g[score].rank().corr(g["fwd"].rank()), include_groups=False)


def run(name: str, out: Path = OUT / "intraday_multi", models: Path = MODELS) -> dict:
    h = HORIZONS[name]
    out = out / name
    out.mkdir(parents=True, exist_ok=True)
    minutes, d, e = historical_inputs(h)
    rows, panel = build_rows(minutes, h, d, e)
    per_day = rows.groupby("session")["symbol"].nunique()
    sessions = np.sort(per_day[per_day >= 200].index)
    rows = rows[rows["session"].isin(sessions)]
    labelled = rows.dropna(subset=["fwd"]).copy()
    labelled["y"] = (labelled["fwd"] > 0).astype(int)
    log(f"{name}: {len(labelled):,} labelled rows, {len(sessions)} sessions, D coverage {labelled['d_score'].notna().mean():.0%}")
    base, inds = list(BRANCH_M), list(INTRA_IND)
    preds, ga_log, ga = [], [], None
    for k in range(h.first_test_session - 1, len(sessions)):
        sess = pd.Timestamp(sessions[k])
        hist = labelled[labelled["session"] < sess]
        if ga is None or (k - h.first_test_session + 1) % h.ga_every_sessions == 0:
            ga = OvernightGA(base, inds, h, seed=k).run(hist, "fwd")
            ga_log.append({"session": str(sess.date()), **ga})
        test = labelled[labelled["session"] == sess].copy()
        y = hist["y"].to_numpy()
        for variant, feats in (("ga", base + ga["indicators"]), ("branch_only", base), ("all_ind", base + inds)):
            test[variant] = XGBoostDecisionLayer(feats, h).fit(hist, y).predict(test)
        test["d_alone"] = test["d_pct_raw"]
        preds.append(test)
        log(f"{name} {sess.date()}: trained on {hist['session'].nunique()} sessions, GA {len(ga['indicators'])}/{len(inds)}")
    pred = pd.concat(preds, ignore_index=True)

    adj = math.sqrt(h.horizon)
    ic = {k: summary(ic_series(pred, k).to_numpy(), h.horizon) for k in SCORES}
    spread = {k: decile_spread(pred[k], pred["fwd"], pred["date"], h.cost_round_trip) for k in SCORES}
    diff = (ic_series(pred, "ga") - ic_series(pred, "d_alone")).dropna()
    gain_t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) / adj)
    sig = pred[pred["bars_left"] >= h.horizon].assign(S=lambda x: x["ga"])
    sims = {m: simulate(sig, panel, pred["date"].min(), pred["date"].max(), m, h, period="intraday") for m in ("fuzzy", "fixed")}
    port = {k: {m: v for m, v in r.items() if m != "equity"} for k, r in sims.items()}
    calmar = lambda x: x["return"] / abs(x["max_drawdown"]) if x["max_drawdown"] < 0 else float("inf")
    gate = {"M1_beats_branch_d_alone": bool(diff.mean() >= 0.005 and gain_t >= 2.0),
            "M2_ga_adds_value": bool(ic["ga"]["ic"] - ic["branch_only"]["ic"] >= 0.003),
            "M3_profitable_after_costs": bool(spread["ga"]["top_net_of_costs"] > 0 and port["fuzzy"]["return"] > 0),
            "M4_fuzzy_beats_fixed_size": bool(calmar(port["fuzzy"]) >= calmar(port["fixed"]))}
    gate["verdict"] = "PASS" if (gate["M1_beats_branch_d_alone"] and gate["M3_profitable_after_costs"]
                                 and gate["M4_fuzzy_beats_fixed_size"]) else "FAIL"
    gate["deploy_ga"] = gate["M2_ga_adds_value"]
    results = {"horizon": name, "rows": len(labelled), "test_sessions": len(preds), "ic": ic,
               "ic_gain_vs_d": float(diff.mean()), "ic_gain_t": gain_t, "spread": spread, "portfolio": port,
               "gate": gate, "ga_runs": ga_log}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    pred[["date", "symbol", "fwd", *SCORES]].to_parquet(out / "predictions.parquet", index=False)

    mdir = models / f"intraday_{name}"
    mdir.mkdir(parents=True, exist_ok=True)
    final_ga = OvernightGA(base, inds, h, seed=7).run(labelled, "fwd")
    feats = base + (final_ga["indicators"] if gate["deploy_ga"] else inds)
    layer = XGBoostDecisionLayer(feats, h).fit(labelled, labelled["y"].to_numpy())
    for seed, m in zip(h.seeds, layer.models):
        m.save_model(mdir / f"xgb_seed{seed}.json")
    (mdir / "model_meta.json").write_text(json.dumps({
        "horizon": name, "bar": h.bar, "horizon_bars": h.horizon, "d_tf": h.d_tf, "features": feats,
        "ga_indicators": final_ga["indicators"], "uses_ga": gate["deploy_ga"],
        "trained_until": str(pd.Timestamp(labelled["date"].max())), "importance": layer.importance(),
        "gate_verdict": gate["verdict"], "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), newline="\n")
    sums = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in sorted(mdir.iterdir()) if f.name != "CHECKSUMS.sha256"]
    (mdir / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    log(f"{name}: GATE {gate['verdict']} {json.dumps({k: v for k, v in gate.items() if k != 'verdict'})}")
    return results


if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or list(HORIZONS)):
        run(n)
