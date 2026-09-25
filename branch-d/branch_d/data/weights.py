"""Market cap and group weightage from share counts.

Share counts come from stock_data.fundamentals ('Ordinary Shares Number'), exported by
extract_shares.py. A count applies from its available_from date; before the first one
the earliest is used -- counts barely move and are bonus-adjusted like the prices.
Weights are FULL market cap, not NSE's free-float.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from branch_d.config import BRANCH_ROOT
from branch_d.graph import _UNLABELLED

SHARES_CSV = BRANCH_ROOT / "artifacts" / "relations" / "shares_outstanding.csv"


def share_panel(calendar: pd.DatetimeIndex, companies: list[str],
                shares_csv: Path = SHARES_CSV) -> pd.DataFrame:
    """[date x company] share count; companies with no count are left out."""
    sh = pd.read_csv(shares_csv, parse_dates=["available_from"])
    cols = {}
    for cid in companies:
        s = sh[sh.company_id == cid].drop_duplicates("available_from", keep="last")
        if s.empty:
            continue
        s = s.set_index("available_from").shares.sort_index()
        cols[cid] = s.reindex(calendar.union(s.index)).ffill().reindex(calendar).fillna(s.iloc[0])
    return pd.DataFrame(cols, index=calendar)


def group_weights(mcap: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Each company's share of its group's total market cap, per date. Unlabelled groups dropped."""
    labelled = groups[~groups.astype(str).str.strip().str.lower().isin(_UNLABELLED)]
    cols = [c for c in mcap.columns if c in labelled.index]
    m = mcap[cols]
    totals = m.T.groupby(labelled[cols]).transform("sum").T
    return m / totals
