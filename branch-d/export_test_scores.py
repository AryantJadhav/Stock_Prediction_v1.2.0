"""Per-stock Branch D v2 scores on each fold's test period, from the saved fold checkpoints.

The gate run kept per-bar AUCs only. This re-scores the test bars with the checkpoints it
saved (no training, nothing fitted) so other branches can use the scores. As a check, the
per-fold xs-AUC of the regenerated `full` scores must match the gate run's fold result.

    python export_test_scores.py --timeframe 1d
Writes artifacts/v2/<experiment>/<tf>/test_scores.parquet:
    timestamp, day, company_id, fold, full, no_graph, reversal, next_abnormal
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from branch_d.config import BRANCH_ROOT, load_config
from branch_d.data.bars import abnormal_returns, bar_returns, load_bars
from branch_d.data.relations import RELATIONS
from branch_d.data.splits import make_folds
from branch_d.model_v2 import RelationalGCN
from branch_d.pipeline_v2 import _bar_positions, _ensemble, _mean, _xs, log, prepare, settings_from_yaml
from branch_d.training.bar_dataset import build_bar_tensors
from branch_d.training.trainer import resolve_device


def _load_models(variant, relations, n_features, hidden, fold_dir, seeds, device):
    models = []
    for seed in seeds:
        m = RelationalGCN(n_features, relations, hidden).to(device)
        m.load_state_dict(torch.load(fold_dir / f"{variant}_seed{seed}.pt", map_location=device))
        models.append(m)
    return models


def export(tf: str, config: Path) -> Path:
    cfg = load_config(config)
    s = settings_from_yaml(config)
    device = resolve_device(cfg.training.device)
    ctx = prepare(cfg, s)
    data = ctx.data
    bars = load_bars(tf, list(data.universe["company_id"]), data.calendar, s.bars_dir)
    ab, _ = abnormal_returns(bar_returns(bars), bars.day, ctx.mcap)
    day_pos = data.calendar.get_indexer(bars.day)
    lag = cfg.model.lag
    art = BRANCH_ROOT / "artifacts" / "v2" / cfg.experiment_name / tf
    frames = []
    for fold in make_folds(data.calendar, lag, cfg.splits):
        fdir = BRANCH_ROOT / "models" / "v2" / cfg.experiment_name / tf / fold.name
        nodes = tuple(json.loads((fdir / "nodes.json").read_text()))
        is_macro = np.array([n in set(data.macro_ids) for n in nodes])
        rels = {r: sp.load_npz(fdir / f"relation_{r}.npz") for r in RELATIONS}
        tr = _bar_positions(day_pos, fold.train, lag)
        te = _bar_positions(day_pos, fold.test, lag)
        t = build_bar_tensors(ab, bars.volume, bars.day, nodes, is_macro, ctx.macro_daily,
                              ctx.industry_weights, data.calendar, tr, lag=lag, clip=cfg.model.return_clip,
                              presence=s.presence, rel_volume_window=s.rel_volume_window, device=device)
        with torch.no_grad():
            full = _load_models("full", rels, t.n_features, cfg.model.hidden, fdir, cfg.training.seeds, device)
            nog = _load_models("no_graph", None, t.n_features, cfg.model.hidden, fdir, cfg.training.seeds, device)
            p_full, y, m = _ensemble(full, t, te)
            p_nog, _, _ = _ensemble(nog, t, te)
        saved = json.loads((art / f"{fold.name}.json").read_text())["variants"]["full"]["xs_auc"]
        again = _mean(_xs(p_full.astype(np.float32), y, m, s.min_stocks))
        if saved is None or again is None or abs(saved - again) > 1e-4:
            raise RuntimeError(f"{tf} {fold.name}: re-scored xs-AUC {again} != gate run {saved}")
        log(f"{tf} {fold.name}: re-scored, xs-AUC {again:.4f} matches gate run")

        reversal = -t.raw_ab[te]
        next_ab = np.vstack([t.raw_ab[1:], np.full((1, t.raw_ab.shape[1]), np.nan)])[te]
        cols = np.flatnonzero(~is_macro)
        rows, cc = np.nonzero(m[:, cols])
        c = cols[cc]
        frames.append(pd.DataFrame({
            "timestamp": bars.close.index[te][rows], "day": bars.day[te][rows],
            "company_id": np.asarray(nodes)[c], "fold": fold.name,
            "full": p_full[rows, c], "no_graph": p_nog[rows, c],
            "reversal": reversal[rows, c], "next_abnormal": next_ab[rows, c]}))
        del t, full, nog
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = art / "test_scores.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)
    log(f"{tf}: wrote {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--config", type=Path, default=BRANCH_ROOT / "configs" / "v2.yaml")
    a = ap.parse_args()
    export(a.timeframe, a.config)
