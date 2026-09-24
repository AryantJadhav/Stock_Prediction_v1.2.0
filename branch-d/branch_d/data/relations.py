"""The seven typed relations of Branch D v2, fixed per fold from training-time information.

Convention: A[i, j] > 0 means node j sends a message to node i. Every relation except
`heavyweight` is row-normalised (a node averages over its neighbours of that type);
`heavyweight` keeps its raw weight so a 55 % heavyweight speaks louder than a 10 % one.

  heavyweight   big -> smaller peers in the same industry, weight = big's industry weight
                at the last training date (directed; nothing flows back up)
  driver        shared commodity/currency driver (curated + knowledge links)
  macro         crude / gold / USDINR -> stock: curated links and train-only |corr| >= threshold
                (directed; stocks never send to macro nodes)
  sector_index  shared SECTORAL index. Size lists (NIFTY 50, MIDCAP 150, ...) are excluded:
                the membership table is today's snapshot, and "is in NIFTY 50 today" tells a
                2021 model which companies were going to grow.
  industry      same industry
  sector        same sector
  comovement    train-only |daily return correlation| >= threshold
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from branch_d.config import BRANCH_ROOT
from branch_d.data.knowledge_links import KNOWLEDGE_LINKS
from branch_d.data.macro_links import resolve_hard_links
from branch_d.graph import _UNLABELLED, _correlation_edges

RELATIONS = ("heavyweight", "driver", "macro", "sector_index", "industry", "sector", "comovement")
MEMBERSHIP_CSV = BRANCH_ROOT / "artifacts" / "relations" / "index_membership.csv"
SIZE_INDICES = frozenset({
    "NIFTY 50", "NIFTY NEXT 50", "NIFTY 100", "NIFTY 200", "NIFTY 500", "NIFTY TOTAL MARKET",
    "NIFTY LARGEMIDCAP 250", "NIFTY MIDCAP 150", "NIFTY MIDCAP 100", "NIFTY MIDCAP 50",
    "NIFTY SMALLCAP 250", "NIFTY SMALLCAP 100", "NIFTY SMALLCAP 50", "NIFTY MICROCAP 250",
    "NIFTY MIDSMALLCAP 400", "INDIA VIX", "SENSEX", "BSE 100", "BSE 200", "BSE 500",
    "BSE LARGECAP", "BSE MIDCAP", "BSE SMALLCAP",
})
FIRST_ADDED_INDEX_ID = 122   # ids from here on were added by Branch D; covered by driver/macro


@dataclass(frozen=True)
class RelationSet:
    nodes: tuple[str, ...]
    is_macro: np.ndarray
    matrices: dict[str, sp.csr_matrix]

    def summary(self) -> dict:
        return {r: int(m.nnz) for r, m in self.matrices.items()}


def _row_normalise(a: sp.spmatrix) -> sp.csr_matrix:
    a = sp.csr_matrix(a, dtype="float64")
    rows = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, rows, out=np.zeros_like(rows), where=rows > 0)
    return sp.csr_matrix(sp.diags(inv) @ a)


def _groups_matrix(groups: dict[str, list[int]], n: int) -> sp.csr_matrix:
    """A[i, j] = number of groups i and j share (i != j)."""
    rows, cols = [], []
    for members in groups.values():
        m = sorted(set(members))
        if len(m) < 2:
            continue
        g_r, g_c = np.meshgrid(m, m, indexing="ij")
        keep = g_r != g_c
        rows.append(g_r[keep])
        cols.append(g_c[keep])
    if not rows:
        return sp.csr_matrix((n, n))
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()


def _label_groups(labels: pd.Series, index: dict[str, int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for cid, label in labels.items():
        if cid in index and str(label).strip().lower() not in _UNLABELLED:
            out.setdefault(str(label), []).append(index[cid])
    return out


def sectoral_memberships(membership: pd.DataFrame) -> pd.DataFrame:
    keep = (~membership["index_name"].isin(SIZE_INDICES)) & (membership["index_id"] < FIRST_ADDED_INDEX_ID)
    return membership[keep]


def heavyweight_matrix(weights_at_train_end: pd.Series, industry: pd.Series,
                       index: dict[str, int], heavy: float) -> sp.csr_matrix:
    n = len(index)
    rows, cols, vals = [], [], []
    w = weights_at_train_end.dropna()
    known = industry[industry.index.isin(w.index) & industry.index.isin(list(index))]
    for label, grp in known.groupby(known):
        if str(label).strip().lower() in _UNLABELLED:
            continue
        ids = list(grp.index)
        for big in ids:
            if w[big] < heavy:
                continue
            for small in ids:
                if small != big and w[small] < w[big]:
                    rows.append(index[small])
                    cols.append(index[big])
                    vals.append(float(w[big]))
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def build_relations(frame: pd.DataFrame, universe: pd.DataFrame, stocks: list[str],
                    macro_ids: tuple[str, ...], train_dates: pd.DatetimeIndex,
                    industry_weights: pd.DataFrame, *, heavy: float = 0.10,
                    correlation_threshold: float = 0.5, macro_correlation_threshold: float = 0.15,
                    min_overlap: int = 120, hard_link_weight: float = 0.5,
                    membership: pd.DataFrame | None = None) -> RelationSet:
    nodes = tuple(sorted(stocks)) + tuple(macro_ids)
    index = {c: i for i, c in enumerate(nodes)}
    n = len(nodes)
    is_macro = np.array([c in set(macro_ids) for c in nodes])
    meta = universe.set_index("company_id").reindex(sorted(stocks))
    by_symbol = {s: c for c, s in meta["symbol"].items()}
    train_end = pd.DatetimeIndex(train_dates).max()

    train = frame[frame["date"].isin(train_dates) & frame["company_id"].isin(nodes)]
    returns = (train.pivot(index="date", columns="company_id", values="close")
               .sort_index().pct_change(fill_method=None))

    m: dict[str, sp.csr_matrix] = {}
    upto = industry_weights.loc[:train_end]
    w_end = upto.ffill().iloc[-1] if len(upto) else pd.Series(dtype=float)
    m["heavyweight"] = heavyweight_matrix(w_end.reindex(sorted(stocks)), meta["industry"], index, heavy)

    drivers: dict[str, list[int]] = {}
    for name, (_id, _label, targets) in KNOWLEDGE_LINKS.items():
        drivers[name] = [index[by_symbol[s]] for s, _d, _r in targets if s in by_symbol]
    resolved, _ = resolve_hard_links(universe[universe["company_id"].isin(stocks)])
    for macro, cids in resolved.items():
        drivers[macro] = [index[c] for c in cids if c in index]
    m["driver"] = _row_normalise(_groups_matrix(drivers, n))

    macro_a = sp.lil_matrix((n, n))
    for macro, cids in resolved.items():
        if macro in index:
            for c in cids:
                if c in index:
                    macro_a[index[c], index[macro]] = hard_link_weight
    for macro in macro_ids:
        if macro not in returns:
            continue
        for c in stocks:
            if c in returns:
                r = returns[c].corr(returns[macro], min_periods=min_overlap)
                if pd.notna(r) and abs(r) >= macro_correlation_threshold:
                    macro_a[index[c], index[macro]] = max(macro_a[index[c], index[macro]], abs(r))
    m["macro"] = _row_normalise(macro_a)

    mem = sectoral_memberships(membership) if membership is not None else pd.DataFrame(columns=["symbol", "index_name"])
    idx_groups: dict[str, list[int]] = {}
    for sym, name in zip(mem["symbol"], mem["index_name"]):
        if sym in by_symbol:
            idx_groups.setdefault(name, []).append(index[by_symbol[sym]])
    m["sector_index"] = _row_normalise(_groups_matrix(idx_groups, n))

    m["industry"] = _row_normalise(_groups_matrix(_label_groups(meta["industry"], index), n))
    m["sector"] = _row_normalise(_groups_matrix(_label_groups(meta["sector"], index), n))

    stock_cols = [c for c in sorted(stocks) if c in returns]
    co = _correlation_edges(returns[stock_cols], stock_cols, correlation_threshold, min_overlap)
    pos = [index[c] for c in stock_cols]
    co_full = sp.lil_matrix((n, n))
    co_coo = co.tocoo()
    for i, j, v in zip(co_coo.row, co_coo.col, co_coo.data):
        co_full[pos[i], pos[j]] = v
    m["comovement"] = _row_normalise(co_full)

    return RelationSet(nodes=nodes, is_macro=is_macro, matrices={r: m[r] for r in RELATIONS})


def load_membership(path: Path = MEMBERSHIP_CSV) -> pd.DataFrame:
    return pd.read_csv(path)
