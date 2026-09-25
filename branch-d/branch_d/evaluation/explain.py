"""What the model learned about macro relations, measured rather than assumed.

Two views per macro node:

1. Data: signed correlation of the macro's (lagged) daily returns with each
   stock's, on training dates only -- the same evidence the graph's correlation
   edges are fitted from -- set against the curated hard links. Curated links
   the data does not support, and strong links nobody curated, are both findings.
2. Model: occlusion. Zero the macro node's input window (a standardised return
   of 0 = "no move") and measure how far each stock's up-probability shifts.
   Influence is the mean absolute shift in probability points; direction is
   the sign of corr(macro's window return, shift) -- whether a rising macro
   pushed the model toward "up" or "down" for that stock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from branch_d.data.features import Panel, log_returns
from branch_d.training.dataset import FoldTensors
from branch_d.training.trainer import predict


def training_correlations(panel: Panel, train_pos: np.ndarray, min_overlap: int) -> pd.DataFrame:
    """[stock x macro] signed return correlation over training dates."""
    r = pd.DataFrame(log_returns(panel.close)[train_pos], columns=list(panel.nodes))
    macros = [n for n, m in zip(panel.nodes, panel.is_macro) if m]
    stocks = [n for n, m in zip(panel.nodes, panel.is_macro) if not m]
    return pd.DataFrame({m: r[stocks].apply(lambda col, m=m: col.corr(r[m], min_periods=min_overlap))
                         for m in macros})


@torch.no_grad()
def occlusion(models: list[torch.nn.Module], tensors: FoldTensors, positions: np.ndarray,
              macro_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-date, per-node probability shift from zeroing one macro node, seed-averaged.

    Returns (shift [dates, N], macro window return [dates]).
    """
    base = np.mean([predict(m, tensors, positions) for m in models], axis=0)
    x = tensors.x.clone()
    x[:, macro_index, :] = 0.0
    blanked = FoldTensors(x=x, y=tensors.y, mask=tensors.mask, scale=tensors.scale)
    occluded = np.mean([predict(m, blanked, positions) for m in models], axis=0)
    idx = torch.as_tensor(positions, device=tensors.x.device)
    macro_move = tensors.x[idx, macro_index, :].sum(dim=-1).cpu().numpy()
    return base - occluded, macro_move


def macro_report(models, tensors: FoldTensors, panel: Panel, positions: np.ndarray,
                 train_pos: np.ndarray, universe: pd.DataFrame,
                 curated: dict[str, list[str]], macro_threshold: float,
                 min_overlap: int, top: int = 15) -> dict:
    info = universe.set_index("company_id")
    corr = training_correlations(panel, train_pos, min_overlap)
    stock_mask = ~panel.is_macro
    live = tensors.mask[torch.as_tensor(positions, device=tensors.x.device)].cpu().numpy()
    report = {}
    for j, node in enumerate(panel.nodes):
        if not panel.is_macro[j]:
            continue
        shift, move = occlusion(models, tensors, positions, j)
        rows = []
        for i in np.flatnonzero(stock_mask):
            ok = live[:, i]
            if ok.sum() < 20:
                continue
            s, mv = shift[ok, i], move[ok]
            direction = float(np.corrcoef(mv, s)[0, 1]) if s.std() > 0 and mv.std() > 0 else None
            cid = panel.nodes[i]
            rows.append({"company_id": cid, "symbol": info.at[cid, "symbol"],
                         "industry": info.at[cid, "industry"],
                         "influence_pp": float(np.abs(s).mean() * 100),
                         "direction": direction,
                         "train_corr": _float(corr.at[cid, node]) if cid in corr.index else None,
                         "curated": cid in set(curated.get(node, []))})
        table = pd.DataFrame(rows).sort_values("influence_pp", ascending=False)
        cur = table[table.curated]
        supported = cur[cur.train_corr.abs() >= macro_threshold]
        discovered = table[(~table.curated) & (table.train_corr.abs() >= macro_threshold)]
        report[node] = {
            "top_influenced": table.head(top).to_dict("records"),
            "influence_by_industry_pp": table.groupby("industry").influence_pp.mean()
                                             .sort_values(ascending=False).head(10).round(3).to_dict(),
            "curated_mean_influence_pp": float(cur.influence_pp.mean()) if len(cur) else None,
            "other_mean_influence_pp": float(table[~table.curated].influence_pp.mean()),
            "curated_links": int(len(cur)),
            "curated_supported_by_data": sorted(supported.symbol),
            "curated_not_supported_by_data": sorted(set(cur.symbol) - set(supported.symbol)),
            "data_links_not_curated": discovered.sort_values("train_corr", key=abs, ascending=False)
                                                .symbol.head(top).tolist(),
        }
    return report


def _float(v) -> float | None:
    return None if pd.isna(v) else float(v)
