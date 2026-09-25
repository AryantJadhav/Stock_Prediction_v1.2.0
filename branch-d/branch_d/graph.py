"""The cross-stock graph: who is connected to whom, and how strongly.

Branch D is the only branch where stocks can see each other. A and B treat each
stock as an independent series (B shares a market proxy, but that is a scalar,
not structure); C re-weights a stock's own history. Here a stock's forecast is
allowed to depend on what its neighbours are doing.

TWO EDGE TYPES.

  sector / industry / sub_industry -- hard, static links from company metadata.
      Two banks are related whether or not their prices happened to co-move last
      quarter. These edges cannot leak: the metadata is not derived from prices.

  return correlation -- soft, learned links. Two stocks that historically move
      together are joined with a weight equal to their correlation.

THE LOOKAHEAD RULE, WHICH IS THE WHOLE POINT OF THIS FILE.

Correlation edges are estimated on TRAINING DATES ONLY and then frozen. Every
split -- train, validation and test -- uses that one frozen adjacency.

It is tempting to recompute correlations per date on a trailing window, and that
would even be defensible, but the naive version of it is how this kind of model
leaks: a correlation computed over dates t-w..t+w, or over the whole corpus,
encodes which stocks WILL move together, and the GCN then propagates tomorrow's
information along today's edges. The result looks like skill and is not. Branch
C already lost a run to a subtler version of this (bar timestamps are the START
of their interval, so `<= anchor` admitted future data), so the rule here is the
blunt one: fit the graph once, on train, and never look at validation or test.

`build_adjacency` therefore takes an explicit `train_dates` argument and raises
if asked to fit on anything else.

MACRO NODES. Crude oil, gold and USDINR enter as extra nodes with no sector, so
they get no metadata edges. They connect in two ways: train-only correlation
with a separate, lower threshold (commodity-vs-stock daily correlations sit
around 0.1-0.3, so the stock-stock cutoff would leave them isolated), and
curated hard links (crude -> paints, tyres, airlines, ...) passed in by the
caller. Their `close` in `frame` must already be lagged to what was known at
the Indian close -- see branch_d.data.loader.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

# Metadata columns that create hard edges, and the weight each contributes.
# Narrower groupings imply a closer relationship, so they carry more weight.
RELATION_WEIGHTS = {
    "sector": 0.3,
    "industry": 0.6,
    "sub_industry": 1.0,
}

# Values that mean "not classified" rather than naming a real group. Grouping on
# these builds a clique out of everything the data provider failed to label.
_UNLABELLED = {"unknown", "", "nan", "none", "n/a", "na", "null"}


class GraphLeakError(RuntimeError):
    """Raised when graph construction is handed dates it must not see."""


@dataclass(frozen=True)
class StockGraph:
    """A frozen adjacency over `stocks`, in their canonical order."""

    stocks: tuple[str, ...]           # every node, macro nodes included
    adjacency: sp.csr_matrix          # symmetric, zero diagonal, non-negative
    normalised: sp.csr_matrix         # D^-1/2 (A + I) D^-1/2, ready for a GCN
    n_metadata_edges: int
    n_correlation_edges: int
    macro_ids: tuple[str, ...] = ()
    n_macro_correlation_edges: int = 0
    n_hard_link_edges: int = 0

    @property
    def n_nodes(self) -> int:
        return len(self.stocks)

    def degree_summary(self) -> dict:
        deg = np.asarray((self.adjacency > 0).sum(axis=1)).ravel()
        return {
            "min": int(deg.min()), "median": int(np.median(deg)),
            "mean": round(float(deg.mean()), 1), "max": int(deg.max()),
            "isolated_nodes": int((deg == 0).sum()),
        }


def _metadata_edges(meta: pd.DataFrame, stocks: list[str]) -> sp.csr_matrix:
    """Hard edges from shared sector / industry / sub_industry."""
    index = {s: i for i, s in enumerate(stocks)}
    n = len(stocks)
    # COO triplets, summed on conversion. Accumulating into a lil_matrix by
    # fancy index instead raises NotImplementedError: scipy will not add a
    # scalar to a sparse selection, and duplicate (i, j) pairs across relation
    # types would not accumulate even if it did.
    rows_acc: list[np.ndarray] = []
    cols_acc: list[np.ndarray] = []
    vals_acc: list[np.ndarray] = []

    for column, weight in RELATION_WEIGHTS.items():
        if column not in meta.columns:
            continue
        for _value, group in meta.groupby(column, observed=True):
            # "Unknown" is the ABSENCE of a label, not a shared attribute. Two
            # stocks we failed to classify are not peers, and treating them as
            # one group is catastrophic here: sub_industry is 97.5% Unknown
            # (516 of 529 stocks), so this clique alone connected 95.6% of all
            # possible pairs and gave a median degree of 517 out of 529. A GCN
            # over a near-complete graph just averages the whole market, which
            # is precisely the collapse-to-a-constant failure Branch B showed.
            if str(_value).strip().lower() in _UNLABELLED:
                continue
            members = [index[s] for s in group.index if s in index]
            if len(members) < 2:
                continue
            # A group of k stocks is a clique. Large sectors would otherwise
            # dominate every other signal, so the weight is divided by the group
            # size: being 1 of 4 sub-industry peers means more than being 1 of
            # 80 stocks that happen to share a sector label.
            share = weight / np.sqrt(len(members))
            grid_r, grid_c = np.meshgrid(members, members, indexing="ij")
            rows_acc.append(grid_r.ravel())
            cols_acc.append(grid_c.ravel())
            vals_acc.append(np.full(grid_r.size, share))

    if not rows_acc:
        return sp.csr_matrix((n, n), dtype="float64")

    out = sp.coo_matrix(
        (np.concatenate(vals_acc),
         (np.concatenate(rows_acc), np.concatenate(cols_acc))),
        shape=(n, n), dtype="float64",
    ).tocsr()
    out.setdiag(0.0)
    out.eliminate_zeros()
    return out


def _correlation_edges(returns: pd.DataFrame, stocks: list[str],
                       threshold: float, min_overlap: int,
                       macro_mask: np.ndarray | None = None,
                       macro_threshold: float | None = None) -> sp.csr_matrix:
    """Soft edges where two nodes' training returns correlate above threshold.

    `returns` must already be restricted to training dates -- see build_adjacency.
    Pairs with fewer than `min_overlap` shared observations are dropped rather
    than trusted: stocks have genuinely different listing dates in this corpus,
    and a correlation from a handful of overlapping days is noise. Any pair
    touching a macro node is cut at `macro_threshold` instead of `threshold`.
    """
    wide = returns.reindex(columns=stocks)
    counts = wide.notna().astype("float64")
    overlap = counts.T.values @ counts.values

    corr = wide.corr(min_periods=min_overlap).values
    corr = np.nan_to_num(corr, nan=0.0)
    # Negative correlations are real relationships, but a GCN averages over
    # neighbours -- a negative edge would pull a stock toward the INVERSE of its
    # neighbour, which this aggregation cannot express. Magnitude only.
    corr = np.abs(corr)
    corr[overlap < min_overlap] = 0.0
    cutoff = np.full(corr.shape, float(threshold))
    if macro_mask is not None and macro_mask.any():
        cutoff[macro_mask[:, None] | macro_mask[None, :]] = macro_threshold
    corr[corr < cutoff] = 0.0
    np.fill_diagonal(corr, 0.0)
    return sp.csr_matrix(corr)


def _hard_link_edges(hard_links: dict[str, list[str]], index: dict[str, int],
                     weight: float) -> sp.csr_matrix:
    """Curated macro -> company edges, symmetric, one edge per distinct pair."""
    pairs: set[tuple[int, int]] = set()
    for source, targets in hard_links.items():
        if source not in index:
            raise ValueError(f"hard-link source {source!r} is not a node in the graph")
        for target in targets:
            if target not in index:
                raise ValueError(f"hard-link target {target!r} (from {source!r}) "
                                 "is not a node in the graph")
            if target != source:
                a, b = index[source], index[target]
                pairs.add((min(a, b), max(a, b)))
    n = len(index)
    if not pairs:
        return sp.csr_matrix((n, n), dtype="float64")
    rows = [p[0] for p in pairs] + [p[1] for p in pairs]
    cols = [p[1] for p in pairs] + [p[0] for p in pairs]
    return sp.coo_matrix((np.full(len(rows), weight), (rows, cols)),
                         shape=(n, n), dtype="float64").tocsr()


def normalise(adjacency: sp.csr_matrix) -> sp.csr_matrix:
    """Symmetric normalisation with self-loops: D^-1/2 (A + I) D^-1/2.

    The self-loop is what lets a node keep its own signal; without it a GCN
    layer replaces each stock's features with its neighbours' and the stock's
    own history is lost. Kipf & Welling (2017), eq. 2.
    """
    with_loops = adjacency + sp.eye(adjacency.shape[0], format="csr")
    degree = np.asarray(with_loops.sum(axis=1)).ravel()
    # An isolated node has degree 1 after the self-loop, never 0, so this is
    # safe -- but guard anyway rather than emit a silent inf.
    inv_sqrt = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree),
                         where=degree > 0)
    d = sp.diags(inv_sqrt)
    return sp.csr_matrix(d @ with_loops @ d)


def build_adjacency(frame: pd.DataFrame, train_dates: pd.DatetimeIndex,
                    correlation_threshold: float = 0.5,
                    min_overlap: int = 120,
                    macro_ids: tuple[str, ...] = (),
                    macro_correlation_threshold: float | None = None,
                    hard_links: dict[str, list[str]] | None = None,
                    hard_link_weight: float = 0.5) -> StockGraph:
    """Build the frozen graph, fitting correlations on `train_dates` only.

    `frame` may span every split -- the stock list and metadata come from all of
    it, because knowing that a company exists and what sector it is in leaks
    nothing. Only the correlation estimate is restricted. Hard links are fixed
    domain knowledge chosen before any data is seen, so they carry no leak.
    """
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["company_id"] = frame["company_id"].astype(str)

    train_dates = pd.DatetimeIndex(pd.to_datetime(train_dates)).unique()
    if len(train_dates) == 0:
        raise GraphLeakError("train_dates is empty; refusing to fit a graph")
    latest_train = train_dates.max()

    stocks = sorted(frame["company_id"].unique())
    meta_cols = [c for c in RELATION_WEIGHTS if c in frame.columns]
    meta = (frame.drop_duplicates("company_id")
            .set_index("company_id")[meta_cols]
            .reindex(stocks).fillna("Unknown"))

    train_rows = frame[frame["date"].isin(train_dates)]
    if train_rows.empty:
        raise GraphLeakError(
            "no rows fall on train_dates; the graph would be fitted on nothing")
    # Belt and braces: even if a caller passes a train_dates that accidentally
    # includes later dates, the slice below can never reach past its own max.
    if train_rows["date"].max() > latest_train:
        raise GraphLeakError(
            f"training slice reaches {train_rows['date'].max()}, past the last "
            f"training date {latest_train}")

    wide = train_rows.pivot_table(index="date", columns="company_id",
                                  values="close")
    # fill_method=None: a missing day stays missing. The old default padded it,
    # inventing a zero return and deflating every correlation it touched.
    returns = wide.sort_index().pct_change(fill_method=None)

    missing = set(macro_ids) - set(stocks)
    if missing:
        raise ValueError(f"macro ids not present in frame: {sorted(missing)}")
    macro_mask = np.isin(stocks, list(macro_ids))
    if macro_correlation_threshold is None:
        macro_correlation_threshold = correlation_threshold

    index = {s: i for i, s in enumerate(stocks)}
    meta_edges = _metadata_edges(meta, stocks)
    corr_edges = _correlation_edges(returns, stocks, correlation_threshold,
                                    min_overlap, macro_mask,
                                    macro_correlation_threshold)
    hard_edges = _hard_link_edges(hard_links or {}, index, hard_link_weight)
    adjacency = sp.csr_matrix(meta_edges + corr_edges + hard_edges)
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()

    upper = sp.triu(corr_edges).tocoo()
    n_macro_corr = int((macro_mask[upper.row] | macro_mask[upper.col]).sum())
    return StockGraph(
        stocks=tuple(stocks),
        adjacency=adjacency,
        normalised=normalise(adjacency),
        n_metadata_edges=int(meta_edges.nnz // 2),
        n_correlation_edges=int(corr_edges.nnz // 2),
        macro_ids=tuple(s for s in stocks if s in set(macro_ids)),
        n_macro_correlation_edges=n_macro_corr,
        n_hard_link_edges=int(hard_edges.nnz // 2),
    )
