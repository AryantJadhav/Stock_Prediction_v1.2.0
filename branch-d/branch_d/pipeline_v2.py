"""Branch D v2 end to end, one timeframe at a time, resumable per (timeframe, fold).

For each fold: build the seven relations from training-time data, build bar tensors,
train `full` (all relations) and `no_graph` (self path only) with each seed, score test
bars with the seed ensemble and with the reversal rule, measure what each relation and
the macro nodes contribute, save. Then pool the folds and apply the v2 gate.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from branch_d.config import BranchDConfig
from branch_d.data.bars import DATA_DIR, abnormal_returns, bar_returns, load_bars
from branch_d.data.loader import LoadedData, load_data
from branch_d.data.relations import MEMBERSHIP_CSV, build_relations, load_membership
from branch_d.data.splits import Fold, final_fold, make_folds
from branch_d.data.weights import SHARES_CSV, group_weights, share_panel
from branch_d.evaluation.gate_v2 import evaluate_gate_v2
from branch_d.evaluation.metrics import decile_spread, xs_auc_per_bar
from branch_d.model_v2 import RelationalGCN
from branch_d.pipeline import fold_stocks
from branch_d.training.bar_dataset import BarTensors, build_bar_tensors
from branch_d.training.bar_trainer import predict_bars, train_bar_model
from branch_d.training.trainer import resolve_device


@dataclass(frozen=True)
class V2Settings:
    timeframes: tuple[str, ...] = ("1d", "1h", "45m", "15m", "5m", "3m")
    heavy: float = 0.10
    presence: float = 0.8
    rel_volume_window: int = 20
    max_bars_per_epoch: int = 20_000
    min_stocks: int = 20
    bars_dir: Path = DATA_DIR
    shares_csv: Path = SHARES_CSV
    membership_csv: Path = MEMBERSHIP_CSV
    extra: dict = field(default_factory=dict)


def settings_from_yaml(path: Path) -> V2Settings:
    import yaml
    raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("v2", {})
    return V2Settings(timeframes=tuple(raw.get("timeframes", V2Settings.timeframes)),
                      heavy=float(raw.get("heavy", 0.10)), presence=float(raw.get("presence", 0.8)),
                      rel_volume_window=int(raw.get("rel_volume_window", 20)),
                      max_bars_per_epoch=int(raw.get("max_bars_per_epoch", 20_000)),
                      min_stocks=int(raw.get("min_stocks", 20)))


@dataclass
class Context:
    data: LoadedData
    mcap: pd.DataFrame
    industry_weights: pd.DataFrame
    macro_daily: pd.DataFrame
    membership: pd.DataFrame


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prepare(cfg: BranchDConfig, s: V2Settings) -> Context:
    data = load_data(cfg.data)
    stocks = data.frame[~data.frame["company_id"].isin(data.macro_ids)]
    daily = stocks.pivot(index="date", columns="company_id", values="close").reindex(data.calendar)
    shares = share_panel(data.calendar, list(daily.columns), s.shares_csv)
    mcap = daily[shares.columns] * shares
    meta = data.universe.set_index("company_id")
    w_ind = group_weights(mcap, meta.loc[mcap.columns, "industry"])
    macro = (data.frame[data.frame["company_id"].isin(data.macro_ids)]
             .pivot(index="date", columns="company_id", values="close").reindex(data.calendar))
    return Context(data, mcap, w_ind, macro, load_membership(s.membership_csv))


def _bar_positions(day_pos: np.ndarray, days: np.ndarray, lag: int) -> np.ndarray:
    pos = np.flatnonzero(np.isin(day_pos, days))
    return pos[pos >= lag - 1]


def _xs(p, y, m, min_stocks) -> np.ndarray:
    return xs_auc_per_bar(torch.from_numpy(p), torch.from_numpy(y), torch.from_numpy(m), min_stocks).numpy()


def _mean(a: np.ndarray) -> float | None:
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def _train_variant(name, relations, t: BarTensors, train_pos, val_pos, cfg, s, device, save_dir):
    def make():
        return RelationalGCN(t.n_features, relations, cfg.model.hidden)

    models, seeds = [], []
    for seed in cfg.training.seeds:
        res = train_bar_model(make, t, train_pos, val_pos, seed=seed, device=device,
                              lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay,
                              batch_bars=cfg.training.batch_dates, max_epochs=cfg.training.max_epochs,
                              patience=cfg.training.patience, max_bars_per_epoch=s.max_bars_per_epoch,
                              min_stocks=s.min_stocks)
        model = make().to(device)
        model.load_state_dict(res.state)
        models.append(model)
        seeds.append({"seed": seed, "best_epoch": res.best_epoch, "best_val_xs_auc": res.best_val_auc,
                      "epochs_run": len(res.history), "gates": model.relation_gates()})
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(res.state, save_dir / f"{name}_seed{seed}.pt")
    return models, seeds


def _ensemble(models, t, positions):
    ps = [predict_bars(m, t, positions) for m in models]
    return np.mean([p for p, _, _ in ps], axis=0), ps[0][1], ps[0][2]


def run_fold(ctx: Context, bars_ab, volume, day, day_pos, fold: Fold, tf: str,
             cfg: BranchDConfig, s: V2Settings, device, fold_dir: Path, model_dir: Path) -> dict:
    data = ctx.data
    lag = cfg.model.lag
    train_end = data.calendar[fold.train.max()]
    stocks = [c for c in fold_stocks(data, train_end) if c in bars_ab.columns]
    g = cfg.graph
    rel = build_relations(data.frame, data.universe, stocks, data.macro_ids, data.calendar[fold.train],
                          ctx.industry_weights, heavy=s.heavy,
                          correlation_threshold=g.correlation_threshold,
                          macro_correlation_threshold=g.macro_correlation_threshold,
                          min_overlap=g.min_overlap, hard_link_weight=g.hard_link_weight,
                          membership=ctx.membership)
    tr = _bar_positions(day_pos, fold.train, lag)
    va = _bar_positions(day_pos, fold.val, lag)
    te = _bar_positions(day_pos, fold.test, lag)
    t = build_bar_tensors(bars_ab, volume, day, rel.nodes, rel.is_macro, ctx.macro_daily,
                          ctx.industry_weights, data.calendar, tr, lag=lag, clip=cfg.model.return_clip,
                          presence=s.presence, rel_volume_window=s.rel_volume_window, device=device)
    model_dir.mkdir(parents=True, exist_ok=True)
    for r, mtx in rel.matrices.items():
        sp.save_npz(model_dir / f"relation_{r}.npz", mtx)
    (model_dir / "nodes.json").write_text(json.dumps(list(rel.nodes)))

    out = {"fold": fold.name, "stocks": len(stocks), "relations_edges": rel.summary(),
           "bars": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))}, "variants": {}}
    per_bar = {}
    t0 = time.time()
    full_models, full_seeds = _train_variant("full", rel.matrices, t, tr, va, cfg, s, device, model_dir)
    nog_models, nog_seeds = _train_variant("no_graph", None, t, tr, va, cfg, s, device, model_dir)
    out["train_seconds"] = round(time.time() - t0, 1)

    p_full, y, m = _ensemble(full_models, t, te)
    p_nog, _, _ = _ensemble(nog_models, t, te)
    reversal = -np.nan_to_num(t.raw_ab[te], nan=0.0)
    next_ab = np.vstack([t.raw_ab[1:], np.full((1, t.raw_ab.shape[1]), np.nan)])[te]
    for name, score, seeds in (("full", p_full, full_seeds), ("no_graph", p_nog, nog_seeds),
                               ("reversal", reversal, None)):
        per_bar[name] = _xs(score.astype(np.float32), y, m, s.min_stocks)
        spread = decile_spread(score, next_ab, m, min_stocks=s.min_stocks)
        out["variants"][name] = {"xs_auc": _mean(per_bar[name]),
                                 "decile_spread_bps": None if not np.isfinite(spread).any()
                                 else round(float(np.nanmean(spread)) * 1e4, 3)}
        if seeds is not None:
            out["variants"][name]["seeds"] = seeds

    occl = {}
    for i, r in enumerate(rel.matrices):
        for mod in full_models:
            mod.relation_mask[i] = 0.0
        p, _, _ = _ensemble(full_models, t, te)
        occl[r] = _mean(_xs(p.astype(np.float32), y, m, s.min_stocks))
        for mod in full_models:
            mod.relation_mask[i] = 1.0
    saved = t.macro_win.clone()
    t.macro_win.zero_()
    p, _, _ = _ensemble(full_models, t, te)
    t.macro_win.copy_(saved)
    occl["macro_inputs"] = _mean(_xs(p.astype(np.float32), y, m, s.min_stocks))
    base = out["variants"]["full"]["xs_auc"]
    out["occlusion_xs_auc_drop"] = {k: None if v is None or base is None else round(base - v, 5)
                                    for k, v in occl.items()}

    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fold_dir / f"{fold.name}_per_bar.npz", **per_bar)
    (fold_dir / f"{fold.name}.json").write_text(json.dumps(_jsonable(out), indent=2), newline="\n")
    del t, full_models, nog_models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_timeframe(ctx: Context, tf: str, cfg: BranchDConfig, s: V2Settings,
                  artifacts: Path, models: Path) -> dict:
    device = resolve_device(cfg.training.device)
    data = ctx.data
    t0 = time.time()
    bars = load_bars(tf, list(data.universe["company_id"]), data.calendar, s.bars_dir)
    ab, _market = abnormal_returns(bar_returns(bars), bars.day, ctx.mcap)
    day_pos = data.calendar.get_indexer(bars.day)
    log(f"{tf}: {len(bars.day)} bars x {ab.shape[1]} stocks loaded in {time.time() - t0:.0f}s")
    folds = make_folds(data.calendar, cfg.model.lag, cfg.splits)
    tf_dir = artifacts / tf
    results = []
    for fold in folds:
        done = tf_dir / f"{fold.name}.json"
        if done.exists():
            log(f"{tf} {fold.name}: already done, loaded")
            results.append(json.loads(done.read_text()))
            continue
        res = run_fold(ctx, ab, bars.volume, bars.day, day_pos, fold, tf, cfg, s, device,
                       tf_dir, models / tf / fold.name)
        v = res["variants"]
        log(f"{tf} {fold.name}: xs-AUC full {_f(v['full']['xs_auc'])} no_graph {_f(v['no_graph']['xs_auc'])} "
            f"reversal {_f(v['reversal']['xs_auc'])} ({res['train_seconds']}s)")
        results.append(res)

    fold_auc = {n: {r["fold"]: r["variants"][n]["xs_auc"] for r in results} for n in ("full", "no_graph", "reversal")}
    pooled = {}
    for n in ("full", "no_graph", "reversal"):
        arrays = [np.load(tf_dir / f"{r['fold']}_per_bar.npz")[n] for r in results]
        pooled[n] = _mean(np.concatenate(arrays))
    summary = {"timeframe": tf, "pooled_xs_auc": pooled, "fold_xs_auc": fold_auc,
               "gate": evaluate_gate_v2(fold_auc, pooled), "folds": results}
    (tf_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2), newline="\n")
    log(f"{tf}: GATE {summary['gate']['verdict']}  pooled {pooled}")
    return summary


def train_final(ctx: Context, tf: str, cfg: BranchDConfig, s: V2Settings, out_dir: Path, verdict: str) -> dict:
    """Deployable `full` model for a timeframe, trained up to the last usable date."""
    device = resolve_device(cfg.training.device)
    data = ctx.data
    bars = load_bars(tf, list(data.universe["company_id"]), data.calendar, s.bars_dir)
    ab, _ = abnormal_returns(bar_returns(bars), bars.day, ctx.mcap)
    day_pos = data.calendar.get_indexer(bars.day)
    fold = final_fold(data.calendar, cfg.model.lag, cfg.splits)
    stocks = [c for c in fold_stocks(data, data.calendar[fold.train.max()]) if c in ab.columns]
    g = cfg.graph
    rel = build_relations(data.frame, data.universe, stocks, data.macro_ids, data.calendar[fold.train],
                          ctx.industry_weights, heavy=s.heavy, correlation_threshold=g.correlation_threshold,
                          macro_correlation_threshold=g.macro_correlation_threshold,
                          min_overlap=g.min_overlap, hard_link_weight=g.hard_link_weight,
                          membership=ctx.membership)
    tr, va = _bar_positions(day_pos, fold.train, cfg.model.lag), _bar_positions(day_pos, fold.val, cfg.model.lag)
    t = build_bar_tensors(ab, bars.volume, bars.day, rel.nodes, rel.is_macro, ctx.macro_daily,
                          ctx.industry_weights, data.calendar, tr, lag=cfg.model.lag, clip=cfg.model.return_clip,
                          presence=s.presence, rel_volume_window=s.rel_volume_window, device=device)
    out_dir.mkdir(parents=True, exist_ok=True)
    _models, seeds = _train_variant("full", rel.matrices, t, tr, va, cfg, s, device, out_dir)
    for r, mtx in rel.matrices.items():
        sp.save_npz(out_dir / f"relation_{r}.npz", mtx)
    (out_dir / "nodes.json").write_text(json.dumps(list(rel.nodes)))
    np.savez(out_dir / "scales.npz", **t.scales)
    meta = {"experiment": cfg.experiment_name, "timeframe": tf, "gate_verdict": verdict,
            "train_days": [str(data.calendar[fold.train.min()].date()), str(data.calendar[fold.train.max()].date())],
            "val_days": [str(data.calendar[fold.val.min()].date()), str(data.calendar[fold.val.max()].date())],
            "lag": cfg.model.lag, "hidden": list(cfg.model.hidden), "features": t.n_features,
            "relations": rel.summary(), "seeds": seeds, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "model_meta.json").write_text(json.dumps(_jsonable(meta), indent=2), newline="\n")
    sums = [f"{_sha256(p)}  {p.name}" for p in sorted(out_dir.iterdir()) if p.name != "CHECKSUMS.sha256"]
    (out_dir / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    return meta


def _f(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
