"""Branch E end to end: announcements -> labels -> FinBERT features -> heads -> PPO -> gate."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from branch_e.announcements import attach_labels, drop_routine, load_announcements, split_of
from branch_e.finbert import features_for
from branch_e.gate import evaluate_gate
from branch_e.heads import predict, train_head
from branch_e.metrics import (average_precision, bootstrap_ap_ratio, recall_and_far,
                              threshold_at_false_alarm_rate, to_events)
from branch_e.ppo import train_ppo
from branch_e.prices import build_prices, read_bhavcopy
from branch_e.settings import ARTIFACTS, MODELS, SETTINGS, Settings

SESSIONS = ("pre_open", "in_session", "after_close")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_dataset(s: Settings = SETTINGS) -> pd.DataFrame:
    prices = build_prices(read_bhavcopy(s), s)
    log(f"prices: {len(prices.calendar)} trading days {prices.calendar.min().date()} -> "
        f"{prices.calendar.max().date()}, {prices.ret.shape[1]} symbols")
    ann = load_announcements()
    kept = drop_routine(ann, s)
    log(f"announcements: {len(ann):,} loaded, {len(kept):,} after dropping routine paperwork")
    lab = attach_labels(kept, prices, s)
    lab["split"] = split_of(lab["reaction_day"], prices.calendar, s)
    lab["event"] = lab["symbol"] + "|" + lab["reaction_day"].dt.strftime("%Y-%m-%d")
    log(f"labelled (liquid, priced): {len(lab):,} announcements, {lab['event'].nunique():,} events, "
        f"crash rate {lab.groupby('event')['crash'].max().mean():.4f}")
    return lab


def feature_matrix(lab: pd.DataFrame, probs: np.ndarray, cls: np.ndarray, mean=None, std=None):
    c = cls.astype(np.float32)
    if mean is None:
        tr = (lab["split"] == "train").to_numpy()
        mean, std = c[tr].mean(0), c[tr].std(0) + 1e-6       # scaler fitted on training rows only
    sess = np.stack([(lab["session"] == k).to_numpy() for k in SESSIONS], 1).astype(np.float32)
    x = np.hstack([(c - mean) / std, probs.astype(np.float32), sess]).astype(np.float32)
    return x, mean, std


def _eval(score_va, score_te, va, te, s: Settings) -> dict:
    thr = threshold_at_false_alarm_rate(score_va, va["crash"].to_numpy(), va["event"].to_numpy(), s.false_alarm_rate)
    out = recall_and_far(score_te, te["crash"].to_numpy(), te["event"].to_numpy(), thr)
    out["ap"] = average_precision(score_te, te["crash"].to_numpy(), te["event"].to_numpy())
    out["val_ap"] = average_precision(score_va, va["crash"].to_numpy(), va["event"].to_numpy())
    out["threshold"] = thr
    return out


def run(s: Settings = SETTINGS, artifacts: Path = ARTIFACTS / "gate_run", models: Path = MODELS / "current") -> dict:
    artifacts.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lab = build_dataset(s)
    probs, cls = features_for(lab["text"], s, log=log)
    x, mean, std = feature_matrix(lab, probs, cls)
    sp = lab["split"].to_numpy()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    y = lab["crash"].to_numpy()
    g = lab["event"].to_numpy()
    for name, m in (("train", tr), ("val", va), ("test", te)):
        if not m.any() or y[m].sum() == 0:
            raise ValueError(f"the {name} period has no labelled announcements or no crashes")
        log(f"{name}: {m.sum():,} announcements, {len(set(g[m])):,} events, "
            f"{int(to_events(y[m] * 1.0, y[m], g[m])[1].sum())} crash events")

    scores = {"finbert_zero_shot": probs[:, 1]}
    detail = {}
    for kind in ("plain", "combo"):
        runs = [train_head(kind, x[tr], y[tr], x[va], y[va], g[va], seed, device, s) for seed in s.seeds]
        scores[kind] = np.mean([predict(r.model, x, device) for r in runs], axis=0)
        detail[kind] = [{"seed": sd, "best_epoch": r.best_epoch, "val_ap": r.best_val_ap} for sd, r in zip(s.seeds, runs)]
        log(f"{kind}: val AP per seed {[round(r.best_val_ap, 4) for r in runs]}")
        if kind == "combo":
            combo_runs = runs
    ppo_runs = [train_ppo(r.model, x[tr], y[tr], x[va], y[va], g[va], seed, device, s)
                for r, seed in zip(combo_runs, s.seeds)]
    scores["ppo"] = np.mean([predict(r.actor, x, device) for r in ppo_runs], axis=0)
    detail["ppo"] = [{"seed": sd, "best_round": r.best_round, "val_ap": r.best_val_ap, "history": r.history}
                     for sd, r in zip(s.seeds, ppo_runs)]
    log(f"ppo: best round per seed {[r.best_round for r in ppo_runs]}, val AP {[round(r.best_val_ap, 4) for r in ppo_runs]}")

    vdf, tdf = lab[va], lab[te]
    test = {k: _eval(v[va], v[te], vdf, tdf, s) for k, v in scores.items()}
    _, ev_y = to_events(y[te] * 1.0, y[te], g[te])
    base = float(ev_y.mean())
    ci = bootstrap_ap_ratio(scores["ppo"][te], y[te], g[te], tdf["reaction_day"].to_numpy(), s.bootstrap)
    gate = evaluate_gate(test, base, ci)

    # Reported, not gating: per announcement type (PPO), at PPO's validation threshold.
    thr = test["ppo"]["threshold"]
    by_type = (tdf.assign(score=scores["ppo"][te]).groupby("category")
               .apply(lambda d: pd.Series({"announcements": len(d), "crashes": int(d["crash"].sum()),
                                           "caught": int(((d["score"] > thr) & (d["crash"] == 1)).sum()),
                                           "flagged": int((d["score"] > thr).sum())}), include_groups=False)
               .sort_values("crashes", ascending=False).head(25))
    results = {"base_rate_test": base, "test": test, "gate": gate, "training": detail,
               "by_type_ppo": by_type.reset_index().to_dict(orient="records"),
               "counts": {k: int(m.sum()) for k, m in (("train", tr), ("val", va), ("test", te))}}
    (artifacts / "results.json").write_text(json.dumps(results, indent=2, default=float), newline="\n")
    lab.loc[va | te, ["news_id", "symbol", "category", "headline", "published", "reaction_day", "abnormal",
                      "crash", "split", "event"]].assign(
        **{f"score_{k}": v[va | te] for k, v in scores.items()}).to_parquet(artifacts / "scores.parquet", index=False)

    models.mkdir(parents=True, exist_ok=True)
    for kind, rs in (("combo", combo_runs), ("ppo", [r.actor for r in ppo_runs])):
        for sd, r in zip(s.seeds, rs):
            torch.save((r.model if kind == "combo" else r).state_dict(), models / f"{kind}_seed{sd}.pt")
    np.savez(models / "scaler.npz", mean=mean, std=std)
    meta = {"finbert": s.finbert, "features": int(x.shape[1]), "sessions": SESSIONS,
            "thresholds": {k: v["threshold"] for k, v in test.items()}, "gate_verdict": gate["verdict"],
            "crash_threshold": s.crash_threshold, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (models / "model_meta.json").write_text(json.dumps(meta, indent=2), newline="\n")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(models.iterdir())
            if p.name != "CHECKSUMS.sha256"]
    (models / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    log(f"GATE {gate['verdict']}: " + json.dumps({k: v.get("pass") for k, v in gate.items() if isinstance(v, dict)}))
    return results
