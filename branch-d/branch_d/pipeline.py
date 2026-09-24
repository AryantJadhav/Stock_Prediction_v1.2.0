"""End to end: load, fold, build each variant's graph, train seeds, evaluate, explain, save.

Variants (retrained, not zeroed at inference, so each control is a fair fit):
  full         stocks + crude/gold/USDINR nodes, metadata + correlation + curated edges
  stock_graph  stocks only, metadata + correlation edges      -> isolates the macro nodes
  no_graph     stocks only, identity adjacency (no relations) -> isolates the graph itself
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from branch_d.config import BranchDConfig
from branch_d.data.features import build_panel
from branch_d.data.loader import LoadedData, load_data
from branch_d.data.macro_links import resolve_hard_links
from branch_d.data.splits import Fold, final_fold, make_folds
from branch_d.evaluation.explain import macro_report
from branch_d.evaluation.gate import evaluate_gate
from branch_d.evaluation.metrics import auc_or_none, daily_aucs, direction_metrics
from branch_d.graph import StockGraph, build_adjacency
from branch_d.model import TRNetGCN
from branch_d.training.dataset import FoldTensors, build_tensors
from branch_d.training.trainer import masked_targets, predict, resolve_device, train_model


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fold_stocks(data: LoadedData, train_end: pd.Timestamp) -> list[str]:
    """Stocks that had traded by the last training date. The graph is fixed at
    training time, so a company that lists later is not a node in that fold."""
    stocks = data.frame[~data.frame["company_id"].isin(data.macro_ids)]
    first = stocks.groupby("company_id")["date"].min()
    return sorted(first.index[first <= train_end])


def variant_graph(variant: str, data: LoadedData, stocks: list[str], train_dates: pd.DatetimeIndex,
                  cfg: BranchDConfig, links: dict[str, list[str]]):
    if variant == "no_graph":
        return tuple(stocks), sp.identity(len(stocks), format="csr"), None
    use_macro = variant == "full"
    keep = set(stocks) | (set(data.macro_ids) if use_macro else set())
    g = cfg.graph
    graph = build_adjacency(
        data.frame[data.frame["company_id"].isin(keep)], train_dates,
        correlation_threshold=g.correlation_threshold, min_overlap=g.min_overlap,
        macro_ids=data.macro_ids if use_macro else (),
        macro_correlation_threshold=g.macro_correlation_threshold,
        hard_links={m: [t for t in ts if t in keep] for m, ts in links.items() if m in keep}
        if use_macro else None,
        hard_link_weight=g.hard_link_weight)
    return graph.stocks, graph.normalised, graph


def graph_summary(graph: StockGraph | None, n_nodes: int) -> dict:
    if graph is None:
        return {"nodes": n_nodes, "edges": 0}
    return {"nodes": graph.n_nodes, "metadata_edges": graph.n_metadata_edges,
            "correlation_edges": graph.n_correlation_edges,
            "macro_correlation_edges": graph.n_macro_correlation_edges,
            "hard_link_edges": graph.n_hard_link_edges, "degree": graph.degree_summary()}


def _span(calendar: pd.DatetimeIndex, pos: np.ndarray) -> list[str] | None:
    return [str(calendar[pos.min()].date()), str(calendar[pos.max()].date())] if len(pos) else None


def train_variant(variant, fold: Fold, data: LoadedData, stocks, cfg: BranchDConfig, links,
                  device, save_dir: Path | None):
    train_dates = data.calendar[fold.train]
    nodes, a_hat, graph = variant_graph(variant, data, stocks, train_dates, cfg, links)
    panel = build_panel(data.frame, data.calendar, nodes, data.macro_ids)
    tensors = build_tensors(panel, cfg.model.lag, cfg.model.return_clip, fold.train, device)

    def make():
        return TRNetGCN(cfg.model.lag, a_hat, cfg.model.hidden)

    models, seeds = [], []
    for seed in cfg.training.seeds:
        res = train_model(make, tensors, fold.train, fold.val, cfg.training, seed, device)
        model = make().to(device)
        model.load_state_dict(res.state)
        models.append(model)
        seeds.append({"seed": seed, "best_epoch": res.best_epoch, "best_val_auc": res.best_val_auc,
                      "epochs_run": len(res.history), "history": res.history})
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(res.state, save_dir / f"{variant}_seed{seed}.pt")
    if save_dir is not None:
        sp.save_npz(save_dir / f"{variant}_a_hat.npz", sp.csr_matrix(a_hat))
        (save_dir / f"{variant}_nodes.json").write_text(json.dumps(list(nodes)))
        np.save(save_dir / f"{variant}_scale.npy", tensors.scale)
    return nodes, panel, tensors, models, seeds, graph


def evaluate_variant(models, tensors: FoldTensors, positions: np.ndarray):
    per_seed = [predict(m, tensors, positions) for m in models]
    p = np.mean(per_seed, axis=0)
    y, mask = masked_targets(tensors, positions)
    metrics = direction_metrics(y[mask], p[mask])
    days = daily_aucs(y, p, mask)
    metrics["cross_sectional_auc"] = float(np.mean(days)) if days else None
    metrics["per_seed_auc"] = [auc_or_none(y[mask], s[mask]) for s in per_seed]
    return metrics, y, p, mask, days


def run(cfg: BranchDConfig, artifacts_dir: Path, models_dir: Path, explain: bool = True) -> dict:
    device = resolve_device(cfg.training.device)
    log(f"device={device}  experiment={cfg.experiment_name}")
    data = load_data(cfg.data)
    links, unresolved = resolve_hard_links(data.universe)
    folds = make_folds(data.calendar, cfg.model.lag, cfg.splits)
    log(f"loaded {data.universe.shape[0]} stocks, {len(data.calendar)} dates "
        f"{data.calendar[0].date()}..{data.calendar[-1].date()}, macro coverage {data.macro_coverage}")
    log(f"calendar repair: {asdict(data.quality)}")

    results = {"experiment": cfg.experiment_name, "config": _jsonable(asdict(cfg)),
               "data": {"stocks": int(data.universe.shape[0]), "dates": len(data.calendar),
                        "first_date": str(data.calendar[0].date()),
                        "last_date": str(data.calendar[-1].date()),
                        "macro_coverage": data.macro_coverage,
                        "calendar_repair": asdict(data.quality),
                        "stock_corpus_sha256": _sha256(cfg.data.stock_corpus)},
               "hard_links": {m: len(v) for m, v in links.items()},
               "hard_links_unresolved": unresolved, "folds": []}
    pooled: dict[str, dict[str, list]] = {v: {"y": [], "p": [], "days": []} for v in cfg.variants}
    prediction_rows = []
    explain_ctx = None

    for fold in folds:
        train_end = data.calendar[fold.train.max()]
        stocks = fold_stocks(data, train_end)
        fres = {"fold": fold.name, "train": _span(data.calendar, fold.train),
                "val": _span(data.calendar, fold.val), "test": _span(data.calendar, fold.test),
                "stocks": len(stocks), "variants": {}}
        for variant in cfg.variants:
            t0 = time.time()
            nodes, panel, tensors, models, seeds, graph = train_variant(
                variant, fold, data, stocks, cfg, links, device, models_dir / fold.name)
            metrics, y, p, mask, days = evaluate_variant(models, tensors, fold.test)
            fres["variants"][variant] = {"graph": graph_summary(graph, len(nodes)),
                                         "test": metrics, "seeds": seeds,
                                         "seconds": round(time.time() - t0, 1)}
            pooled[variant]["y"].append(y[mask])
            pooled[variant]["p"].append(p[mask])
            pooled[variant]["days"].extend(days)
            rows, cols = np.nonzero(mask)
            prediction_rows.append(pd.DataFrame({
                "date": data.calendar[fold.test[rows]], "company_id": np.array(nodes)[cols],
                "fold": fold.name, "variant": variant, "p_up": p[rows, cols], "y_up": y[rows, cols]}))
            log(f"{fold.name} {variant:<11} test AUC={_fmt(metrics.get('auc'))} "
                f"xs-AUC={_fmt(metrics.get('cross_sectional_auc'))} n={metrics['n']} "
                f"best epochs={[s['best_epoch'] for s in seeds]} ({fres['variants'][variant]['seconds']}s)")
            if variant == "full" and fold is folds[-1]:
                explain_ctx = (models, tensors, panel, fold)
            else:
                del models, tensors
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ns = {v: fres["variants"][v]["test"]["n"] for v in cfg.variants}
        if len(set(ns.values())) != 1:
            raise RuntimeError(f"{fold.name}: variants scored different samples {ns}")
        results["folds"].append(fres)

    fold_auc = {v: {f["fold"]: f["variants"][v]["test"].get("auc") for f in results["folds"]}
                for v in cfg.variants}
    pooled_metrics = {}
    for v in cfg.variants:
        m = direction_metrics(np.concatenate(pooled[v]["y"]), np.concatenate(pooled[v]["p"]))
        m["cross_sectional_auc"] = float(np.mean(pooled[v]["days"])) if pooled[v]["days"] else None
        pooled_metrics[v] = m
    results["pooled_test"] = pooled_metrics
    results["gate"] = evaluate_gate(fold_auc, {v: pooled_metrics[v].get("auc") for v in cfg.variants})
    log(f"GATE: {results['gate']['verdict']}  {json.dumps(results['gate'], default=str)}")

    if explain and explain_ctx is not None:
        models, tensors, panel, fold = explain_ctx
        results["explain"] = {"fold": fold.name, "positions": "test",
                              "macro": macro_report(models, tensors, panel, fold.test, fold.train,
                                                    data.universe, links,
                                                    cfg.graph.macro_correlation_threshold,
                                                    cfg.graph.min_overlap)}

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(prediction_rows, ignore_index=True).to_parquet(artifacts_dir / "test_predictions.parquet")
    (artifacts_dir / "results.json").write_text(json.dumps(_jsonable(results), indent=2))
    log(f"wrote {artifacts_dir / 'results.json'}")
    return results


def train_final(cfg: BranchDConfig, out_dir: Path, verdict: str) -> dict:
    """Deployable 'full' model: trained up to the last usable date, early-stopped
    on the final `val_months`. Not part of the gate -- its numbers are validation only."""
    device = resolve_device(cfg.training.device)
    data = load_data(cfg.data)
    links, _ = resolve_hard_links(data.universe)
    fold = final_fold(data.calendar, cfg.model.lag, cfg.splits)
    stocks = fold_stocks(data, data.calendar[fold.train.max()])
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes, _, _, _, seeds, graph = train_variant("full", fold, data, stocks, cfg, links, device, out_dir)
    meta = {"experiment": cfg.experiment_name, "variant": "full", "gate_verdict": verdict,
            "train": _span(data.calendar, fold.train), "val": _span(data.calendar, fold.val),
            "lag": cfg.model.lag, "hidden": list(cfg.model.hidden), "nodes": len(nodes),
            "macro_ids": list(data.macro_ids), "graph": graph_summary(graph, len(nodes)),
            "seeds": [{k: s[k] for k in ("seed", "best_epoch", "best_val_auc", "epochs_run")}
                      for s in seeds],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "model_meta.json").write_text(json.dumps(_jsonable(meta), indent=2))
    sums = [f"{_sha256(p)}  {p.name}" for p in sorted(out_dir.iterdir()) if p.name != "CHECKSUMS.sha256"]
    # newline="\n": on Windows the default writes CRLF, which `sha256sum -c` rejects.
    (out_dir / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n", newline="\n")
    log(f"final model saved to {out_dir}")
    return meta


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
