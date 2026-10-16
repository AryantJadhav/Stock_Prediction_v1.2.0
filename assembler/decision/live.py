"""Live run of the saved decision layer on data after every model's training.

Nothing is refitted. Inputs are each branch's live scores:
  Branch B   branch-b/production/predictions/live_<date>/  (local 1d TFT, tf_1d_ret.ckpt)
  Branch C   none (closed; its feature stays missing, as XGBoost allows)
  Branch D   branch-d/artifacts/live_daily/scores_1d.parquet (deployable 1d model on bhavcopy)
  Branch E   branch-e/artifacts/live/scores.parquet          (deployed Combo Loss heads)
  prices     stock_data.nse_bhavcopy_daily

Short-term: every trading day from `since` to the last close is scored by
models/short_term; decisions whose 10-session outcome is already known are checked
against it (rank IC, top-decile excess return, portfolio with fuzzy and fixed sizing,
equal-weight market), and the last close gives TODAY's picks, sized by the Fuzzy Logic
controller for the given fund. Long-term: the latest monthly decision from models/long_term.

    python -m assembler.decision.live --fund 1000000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from assembler.decision import branches as br
from assembler.decision.backtest import simulate
from assembler.decision.fuzzy import size_positions
from assembler.decision.market import INDICATORS, build_panel, forward_abnormal, indicators, read_bhavcopy
from assembler.decision.metrics import decile_spread, summary
from assembler.decision.settings import FUZZY, MODELS, OUT, REPO, SHORT

B_LIVE = REPO / "branch-b" / "production" / "predictions"
D_LIVE = REPO / "branch-d" / "artifacts" / "live_daily" / "scores_1d.parquet"
E_LIVE = REPO / "branch-e" / "artifacts" / "live" / "scores.parquet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_models(folder: Path) -> tuple[list[xgb.XGBClassifier], dict]:
    meta = json.loads((folder / "model_meta.json").read_text())
    models = []
    for p in sorted(folder.glob("xgb_seed*.json")):
        m = xgb.XGBClassifier()
        m.load_model(p)
        models.append(m)
    return models, meta


def score(models, feats, df) -> np.ndarray:
    x = df[feats].to_numpy(np.float32)
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def latest_b() -> Path:
    runs = sorted(p for p in B_LIVE.glob("live_*") if (p / "branch_b_predictions.parquet").exists())
    return runs[-1] / "branch_b_predictions.parquet"


def branch_b_live(cmap: dict) -> pd.DataFrame:
    b = pd.read_parquet(latest_b(), columns=["company_id", "prediction_timestamp", "horizon", "relative_return_q50", "status"])
    b = b[b["status"] == "OK"]
    b["date"] = pd.to_datetime(b["prediction_timestamp"]).dt.normalize()
    w = b.pivot_table(index=["date", "company_id"], columns="horizon", values="relative_return_q50").reset_index()
    w["symbol"] = w["company_id"].astype(str).map(cmap)
    return w.rename(columns={"h1": "b_p1", "h5": "b_p5", "h10": "b_p10"})[["date", "symbol", "b_p1", "b_p5", "b_p10"]].dropna(subset=["symbol"])


def short_term_rows(since: str, cal_panel) -> pd.DataFrame:
    cmap = br.symbol_map()
    panel, cal = cal_panel, cal_panel.close.index
    universe = sorted(set(cmap.values()) & set(panel.close.columns))
    days = cal[cal >= pd.Timestamp(since)]
    rows = pd.DataFrame([(d, s) for d in days for s in universe], columns=["date", "symbol"])
    rows = rows.merge(branch_b_live(cmap), on=["date", "symbol"], how="left")
    rows["c_pred"] = np.nan
    d = pd.read_parquet(D_LIVE)
    d["date"] = pd.to_datetime(d["day"]).dt.normalize()
    rows = rows.merge(d[["date", "symbol", "p"]].rename(columns={"p": "d_full"}), on=["date", "symbol"], how="left")
    rows["d_nograph"] = np.nan                      # the deployable D has only the `full` model
    e = pd.read_parquet(E_LIVE)
    e["date"] = br.decision_day(pd.to_datetime(e["published"]), cal)
    e = e.dropna(subset=["date"]).groupby(["date", "symbol"]).agg(e_risk=("risk", "max"), e_count=("risk", "size")).reset_index()
    rows = rows.merge(e, on=["date", "symbol"], how="left")
    e_wide = e.pivot(index="date", columns="symbol", values="e_risk").reindex(cal)
    e5 = e_wide.rolling(5, min_periods=1).max().stack().rename("e_risk_5d").reset_index()
    e5.columns = ["date", "symbol", "e_risk_5d"]
    rows = rows.merge(e5, on=["date", "symbol"], how="left")
    rows["e_count"] = rows["e_count"].fillna(0)
    ind = indicators(panel)
    for name in INDICATORS:
        rows = rows.merge(ind[name].stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    for name, frame in (("atr_raw", ind["atr_pct_14"]), ("close_raw", panel.close_actual)):
        rows = rows.merge(frame.stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    for h in SHORT.horizons_reported:
        rows = rows.merge(forward_abnormal(panel, h, universe).stack().rename(f"fwd_{h}"),
                          left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.dropna(subset=["close_raw"])
    rows["b_alone"], rows["d_alone"] = rows["b_p10"], rows["d_full"]
    rank_cols = ["b_p1", "b_p5", "b_p10", "c_pred", "d_full", "d_nograph", "e_risk", "e_count", "e_risk_5d", *INDICATORS]
    rows[rank_cols] = rows.groupby("date")[rank_cols].rank(pct=True)
    return rows


LATEST_COLS = ["date", "symbol", "S", "rank_pct", "universe", "close_raw", "atr_raw", "e_risk_5d", "stop_pct",
               "target_pct", "risk_reward", "allocation", "fraction", "amount", "shares", "stop_price", "target_price"]


def save_latest(day_rows: pd.DataFrame, fund: float, period: str, path: Path) -> None:
    """Every stock's decision on the latest date (for the app's prediction panel), not only the buys.
    Sizes are the fuzzy controller's for one position on its own; a stock below the confidence bar
    gets a size of 0."""
    d = size_positions(day_rows.dropna(subset=["S", "close_raw"]), fund, period)
    d["rank_pct"] = d["S"].rank(pct=True)
    d["universe"] = len(d)
    below = d["S"] < SHORT.min_confidence
    d.loc[below, ["allocation", "fraction", "amount"]] = 0.0
    d.loc[below, "shares"] = 0
    d[LATEST_COLS].to_parquet(path, index=False)


def cap_to_fund(picks: pd.DataFrame, fund: float) -> pd.DataFrame:
    """The fuzzy controller sizes each trade alone; together a day's picks must not exceed
    the fund. If they do, every position is scaled down by the same factor."""
    total = picks["amount"].sum()
    if total > fund > 0:
        k = fund / total
        picks = picks.assign(amount=picks["amount"] * k, fraction=picks["fraction"] * k)
        picks["shares"] = np.floor(picks["amount"] / picks["close_raw"]).astype(int)
    return picks


def ic_series(df, col, fwd):
    x = df[["date", col, fwd]].dropna()
    x = x[x.groupby("date")[col].transform("size") >= 20]
    return x.groupby("date").apply(lambda g: g[col].rank().corr(g[fwd].rank()), include_groups=False)


def run(fund: float, since: str = "2026-07-01", out: Path = OUT / "live") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cmap = br.symbol_map()
    panel = build_panel(read_bhavcopy(sorted(set(cmap.values()))))
    last = panel.close.index[-1]
    log(f"prices through {last.date()}")

    # ---------------- short-term ----------------
    models, meta = load_models(MODELS / "short_term")
    rows = short_term_rows(since, panel)
    rows["S"] = score(models, meta["features"], rows)
    known = rows.dropna(subset=["fwd_10"])
    rep = {"short_term": {"model_trained_until": meta["trained_until"], "decision_days": int(rows["date"].nunique()),
                          "days_with_known_outcome": int(known["date"].nunique()),
                          "coverage": {"B": float(rows["b_p10"].notna().mean()), "D": float(rows["d_full"].notna().mean()),
                                       "E_any_news": float(rows["e_risk_5d"].notna().mean())}}}
    rep["short_term"]["ic_h10"] = {k: summary(ic_series(known, k, "fwd_10").to_numpy(), SHORT.horizon)
                                   for k in ("S", "b_alone", "d_alone")}
    rep["short_term"]["ic_h5"] = {k: summary(ic_series(rows.dropna(subset=["fwd_5"]), k, "fwd_5").to_numpy(), 5)
                                  for k in ("S", "b_alone", "d_alone")}
    rep["short_term"]["top_decile"] = {k: decile_spread(known[k], known["fwd_10"], known["date"], SHORT.cost_round_trip)
                                       for k in ("S", "b_alone", "d_alone")}
    end = known["date"].max() + pd.Timedelta(days=21)
    sims = {m: simulate(known, panel, known["date"].min(), min(end, last), m, SHORT, fund=fund) for m in ("fuzzy", "fixed")}
    rep["short_term"]["portfolio"] = {k: {m: v for m, v in r.items() if m != "equity"} for k, r in sims.items()}
    mkt = panel.ret.mean(axis=1).fillna(0)
    mkt = (1 + mkt[(mkt.index >= known["date"].min()) & (mkt.index <= min(end, last))]).cumprod()
    rep["short_term"]["portfolio"]["market_equal_weight"] = {"return": float(mkt.iloc[-1] - 1),
                                                            "max_drawdown": float(((mkt - mkt.cummax()) / mkt.cummax()).min())}
    for k, r in sims.items():
        r["equity"].to_csv(out / f"short_term_equity_{k}.csv")

    today = rows[rows["date"] == last].copy()
    save_latest(today, fund, "short", out / "short_term_latest.parquet")
    picks = size_positions(today[today["S"] >= SHORT.min_confidence], fund, "short").sort_values("S", ascending=False)
    picks = cap_to_fund(picks[picks["shares"] > 0].head(SHORT.max_positions), fund)
    cols = ["symbol", "S", "close_raw", "shares", "amount", "fraction", "allocation", "risk_reward",
            "stop_price", "target_price", "stop_pct", "target_pct", "e_risk_5d"]
    picks[cols].to_csv(out / "short_term_picks_today.csv", index=False)
    rep["short_term"]["today"] = {"date": str(last.date()), "candidates": int((today["S"] >= SHORT.min_confidence).sum()),
                                  "picks": int(len(picks)), "invested": float(picks["amount"].sum())}
    known[["date", "symbol", "S", "b_alone", "d_alone", "fwd_5", "fwd_10"]].to_parquet(out / "short_term_scores.parquet", index=False)

    # ---------------- long-term ----------------
    from assembler.decision.long_term import LONG, build as build_long
    lmodels, lmeta = load_models(MODELS / "long_term")
    lrows, _ = build_long(LONG)
    latest = lrows["date"].max()
    ltoday = lrows[lrows["date"] == latest].copy()
    ltoday["S"] = score(lmodels, lmeta["features"], ltoday)
    ltoday["e_risk_5d"] = ltoday["e_risk_21d"]
    save_latest(ltoday, fund, "long", out / "long_term_latest.parquet")
    lpicks = size_positions(ltoday[ltoday["S"] >= LONG.min_confidence], fund, "long").sort_values("S", ascending=False)
    lpicks = cap_to_fund(lpicks[lpicks["shares"] > 0].head(LONG.max_positions), fund)
    lpicks[cols].to_csv(out / "long_term_picks.csv", index=False)
    rep["long_term"] = {"decision_date": str(pd.Timestamp(latest).date()), "model_trained_until": lmeta["trained_until"],
                        "picks": int(len(lpicks)), "invested": float(lpicks["amount"].sum())}

    rep["intraday"] = {"status": "not run: the live 1-minute capture stopped on 2026-09-24; "
                                 "the intraday test already covers 2026-07-27 -> 2026-09-24"}
    rep["fund"] = fund
    (out / "live_report.json").write_text(json.dumps(rep, indent=2, default=float), newline="\n")
    log(json.dumps({k: v for k, v in rep["short_term"].items() if k in ("ic_h10", "today")}, default=float))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fund", type=float, default=1_000_000.0)
    ap.add_argument("--since", default="2026-07-01")
    a = ap.parse_args()
    run(a.fund, a.since)
