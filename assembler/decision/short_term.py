"""Short-term (1-2 weeks) decision layer: walk-forward run, baselines, backtest, gate.

Walk-forward: inside each test fold, every `ga_every` decision dates the system is rebuilt
as it would be overnight -- the Genetic Algorithm picks indicators and XGBoost is refitted
-- using only rows whose forward return had already ended (date <= session - horizon - 1).
It then scores the next `ga_every` decision dates. Scores compared on identical rows:

  ga            XGBoost on branch outputs + GA-chosen indicators   (the system)
  branch_only   XGBoost on branch outputs only
  all_ind       XGBoost on branch outputs + all indicators
  blend         plain average of the branch ranks (B, C, D) -- no learning
  b_alone       Branch B's own 10-day forecast
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision.backtest import simulate
from assembler.decision.dataset import BRANCH_FEATURES, build
from assembler.decision.ga import OvernightGA
from assembler.decision.gate import evaluate
from assembler.decision.market import INDICATORS
from assembler.decision.metrics import daily_ic, decile_spread, summary
from assembler.decision.settings import MODELS, OUT, SHORT, ShortTerm
from assembler.decision.xgb_layer import XGBoostDecisionLayer

SCORES = ("ga", "branch_only", "all_ind", "blend", "b_alone")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def daily_ic_series(pred: pd.DataFrame, score: str, h: int) -> pd.Series:
    df = pred[["date", score, f"fwd_{h}"]].dropna()
    df = df[df.groupby("date")[score].transform("size") >= 20]
    return df.groupby("date").apply(lambda g: g[score].rank().corr(g[f"fwd_{h}"].rank()), include_groups=False)


def _combine(runs: list[dict]) -> dict:
    eq = pd.concat([r["equity"].pct_change().fillna(0) for r in runs])
    curve = (1 + eq).cumprod()
    return {"return": float(curve.iloc[-1] - 1),
            "max_drawdown": float(((curve - curve.cummax()) / curve.cummax()).min()),
            "sharpe": float(eq.mean() / eq.std() * math.sqrt(252)) if eq.std() > 0 else float("nan"),
            "trades": int(sum(r["trades"] for r in runs)),
            "hit_rate": float(np.nansum([r["hit_rate"] * r["trades"] for r in runs]) / max(1, sum(r["trades"] for r in runs))),
            "by_fold": [{k: v for k, v in r.items() if k != "equity"} for r in runs]}


def run(s: ShortTerm = SHORT, out: Path = OUT / "short_term", models: Path = MODELS / "short_term") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows, panel = build(s, log=log)
    cal = panel.close.index
    pos = {d: i for i, d in enumerate(cal)}
    base = [c for c in BRANCH_FEATURES if rows[c].notna().any()]
    inds = list(INDICATORS)
    target = f"fwd_{s.horizon}"
    preds, ga_log = [], []
    for k, (_train_end, t0, t1) in enumerate(s.folds, 1):
        test_dates = np.sort(rows.loc[(rows["date"] >= t0) & (rows["date"] <= t1), "date"].unique())
        for j in range(0, len(test_dates), s.ga_every):
            chunk = test_dates[j:j + s.ga_every]
            d0 = pd.Timestamp(chunk[0])
            cutoff = cal[pos[d0] - s.horizon - 1]
            hist = rows[rows["date"] <= cutoff]
            ga = OvernightGA(base, inds, s, seed=1000 * k + j).run(hist, target)
            ga_log.append({"fold": k, "session": str(d0.date()), "train_until": str(cutoff.date()), **ga})
            test = rows[rows["date"].isin(chunk)].copy()
            y = hist["y"].to_numpy()
            for name, feats in (("ga", base + ga["indicators"]), ("branch_only", base), ("all_ind", base + inds)):
                test[name] = XGBoostDecisionLayer(feats, s).fit(hist, y).predict(test)
            test["fold"] = k
            preds.append(test)
            log(f"fold {k} {d0.date()}: trained on {hist['date'].nunique()} dates up to {cutoff.date()}, "
                f"GA kept {len(ga['indicators'])}/{len(inds)} indicators (fitness {ga['fitness']:.4f})")
    pred = pd.concat(preds, ignore_index=True)
    pred["blend"] = pred[["b_p10", "c_pred", "d_full"]].mean(axis=1)
    pred["b_alone"] = pred["b_p10"]

    res = {"ic": {}, "spread": {}, "by_fold": {}}
    for h in s.horizons_reported:
        res["ic"][f"h{h}"] = {k: summary(daily_ic_series(pred, k, h).to_numpy(), h) for k in SCORES}
    for k in SCORES:
        res["spread"][k] = decile_spread(pred[k], pred[target], pred["date"], s.cost_round_trip)
    ics = {k: daily_ic_series(pred, k, s.horizon) for k in ("ga", "b_alone", "branch_only")}
    diff = (ics["ga"] - ics["b_alone"]).dropna()
    fold_of = pred.drop_duplicates("date").set_index("date")["fold"]
    res["by_fold"] = {int(f): {k: float(daily_ic_series(pred[pred["fold"] == f], k, s.horizon).mean()) for k in SCORES}
                      for f in sorted(pred["fold"].unique())}

    sims = {"fuzzy": [], "fixed": [], "b_alone_fixed": []}
    b_cfg = dataclasses.replace(s, min_confidence=0.9)
    for k, (_e, t0, t1) in enumerate(s.folds, 1):
        p = pred[pred["fold"] == k].assign(S=lambda d: d["ga"])
        end = min(pd.Timestamp(t1) + pd.Timedelta(days=30), cal[-1])
        sims["fuzzy"].append(simulate(p, panel, t0, end, "fuzzy", s))
        sims["fixed"].append(simulate(p, panel, t0, end, "fixed", s))
        sims["b_alone_fixed"].append(simulate(p.assign(S=p["b_alone"]), panel, t0, end, "fixed", b_cfg))
    port = {k: _combine(v) for k, v in sims.items()}

    gate_in = {"ic_gain_vs_b": float(diff.mean()),
               "ic_gain_vs_b_t": float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) / math.sqrt(s.horizon)),
               "ic_gain_vs_b_by_fold": [float(diff[fold_of.reindex(diff.index) == f].mean()) for f in sorted(pred["fold"].unique())],
               "ic_ga": res["ic"][f"h{s.horizon}"]["ga"]["ic"], "ic_branch_only": res["ic"][f"h{s.horizon}"]["branch_only"]["ic"],
               "top_decile_net": res["spread"]["ga"]["top_net_of_costs"], "fuzzy": port["fuzzy"], "fixed": port["fixed"]}
    gate = evaluate(gate_in)
    results = {"rows": len(rows), "test_rows": len(pred), "branch_features": base, "gate_inputs": {
        k: v for k, v in gate_in.items() if k not in ("fuzzy", "fixed")}, "portfolio": port, "gate": gate, **res,
        "ga_runs": ga_log}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    pred.to_parquet(out / "predictions.parquet", index=False)
    _deploy(rows, cal, base, inds, s, models, gate)
    log(f"GATE {gate['verdict']}: {json.dumps({k: v for k, v in gate.items() if k != 'verdict'})}")
    return results


def _deploy(rows, cal, base, inds, s: ShortTerm, models: Path, gate: dict) -> None:
    """The model to use tomorrow: GA on the latest window, XGBoost on all labelled rows."""
    models.mkdir(parents=True, exist_ok=True)
    labelled = rows[rows["date"] <= cal[-s.horizon - 2]]
    ga = OvernightGA(base, inds, s, seed=7).run(labelled, f"fwd_{s.horizon}")
    feats = base + (ga["indicators"] if gate.get("deploy_ga") else inds)
    layer = XGBoostDecisionLayer(feats, s).fit(labelled, labelled["y"].to_numpy())
    for seed, m in zip(s.seeds, layer.models):
        m.save_model(models / f"xgb_seed{seed}.json")
    meta = {"features": feats, "ga_indicators": ga["indicators"], "uses_ga": bool(gate.get("deploy_ga")),
            "trained_until": str(pd.Timestamp(labelled["date"].max()).date()), "horizon": s.horizon,
            "importance": layer.importance(), "gate_verdict": gate["verdict"],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (models / "model_meta.json").write_text(json.dumps(meta, indent=2), newline="\n")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(models.iterdir())
            if p.name != "CHECKSUMS.sha256"]
    (models / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
