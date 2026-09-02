"""Resolve sessions that were ingested twice, keeping the coherent copy.

PROVENANCE. This is a port of ``resolve_duplicate_bars`` from
``branch-b/branch_b/data.py``. It is VENDORED rather than imported because the
Branch A Docker image copies only ``app/``, ``tests/`` and ``README.md`` -- a
runtime import of branch_b would work locally and fail inside the container,
which is the worst of both worlds.

``tests/test_duplicate_bars.py`` asserts this implementation agrees with Branch
B's on the same input whenever branch-b is present on disk, and skips when it is
not. That is what keeps the copy from drifting; if you change the rule here,
change it there and let the test confirm they still match.

WHY NOT keep="first". 452 of 529 exported stocks carry two complete recordings
of 2025-01-02 and 2026-01-02 -- every minute of those sessions appears twice,
with DIFFERENT prices, because one copy is split/bonus-adjusted and the other is
not. Branch B measured that roughly 37% of affected sessions need the LOWER
priced copy. Keeping the first arbitrarily retains the unadjusted series in
those cases, which injects a price discontinuity that never happened.

That matters more for Branch A than anywhere else in this project. GAF windows
are normalised by their OWN min and max, so one spurious jump sets the scale for
its whole window and compresses every genuine return toward zero. At stride 1
roughly ``window_size`` windows per affected stock per timeframe are damaged at
each duplicated session.

THE RULE. For each affected (company, day) the copies are scored on how well
they join the surrounding sessions:

    |open / previous_close - 1|  +  |next_open / close - 1|

and the lowest-scoring copy is kept. A split-adjusted copy joins its neighbours
smoothly; an unadjusted one shows a jump at one edge or the other.

Fallbacks, in order, when continuity cannot be judged (the duplicated day sits
at the edge of the data with no neighbour): prefer the copy with more bars, then
the first. Both are arbitrary but deterministic, and the report records which
rule fired so the choice is never invisible.

Nothing is written to the source data.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd


def resolve_duplicate_bars(frame: pd.DataFrame, timestamp_column: str = "timestamp",
                           company_column: str = "company_id") -> tuple[pd.DataFrame, dict]:
    """Collapse duplicated sessions. Returns (resolved frame, report).

    Accepts Branch A's schema (``timestamp``, no company column required) as
    well as Branch B's (``date``, ``company_id``). A frame without a company
    column is treated as a single company, which is how Branch A loads data --
    one table at a time.
    """
    if frame.empty:
        return frame, {"duplicate_sessions": 0, "rows_dropped": 0}

    data = frame.copy()
    synthetic_company = company_column not in data.columns
    if synthetic_company:
        data[company_column] = "_single"

    duplicated = data.duplicated([company_column, timestamp_column], keep=False)
    if not duplicated.any():
        if synthetic_company:
            data = data.drop(columns=[company_column])
        return data, {"duplicate_sessions": 0, "rows_dropped": 0}

    data["_day"] = pd.to_datetime(data[timestamp_column]).dt.normalize()
    data["_copy"] = data.groupby([company_column, timestamp_column], sort=False).cumcount()

    # Day-level bounds from the FIRST copy only, so the reference prices used to
    # judge continuity are not themselves contaminated by the duplicates.
    clean = data[data["_copy"] == 0]
    bounds = (clean.sort_values(timestamp_column)
              .groupby([company_column, "_day"], sort=True)
              .agg(day_open=("open", "first"), day_close=("close", "last")))

    affected = data.loc[duplicated, [company_column, "_day"]].drop_duplicates()
    drop_index: list = []
    decisions: list[dict] = []

    for company, day in affected.itertuples(index=False):
        try:
            company_days = bounds.loc[company]
        except KeyError:
            continue
        ordered = company_days.index.tolist()
        position = ordered.index(day) if day in ordered else -1
        previous_close = company_days.iloc[position - 1]["day_close"] if position > 0 else np.nan
        next_open = (company_days.iloc[position + 1]["day_open"]
                     if 0 <= position < len(ordered) - 1 else np.nan)

        session = data[(data[company_column] == company) & (data["_day"] == day)]
        scored = []
        for copy_id, part in session.groupby("_copy", sort=True):
            part = part.sort_values(timestamp_column)
            entry = (abs(part["open"].iloc[0] / previous_close - 1)
                     if previous_close == previous_close else np.nan)
            exit_ = (abs(next_open / part["close"].iloc[-1] - 1)
                     if next_open == next_open else np.nan)
            score = np.nan if (entry != entry and exit_ != exit_) else np.nansum([entry, exit_])
            scored.append((copy_id, score, len(part), part.index))
        if len(scored) < 2:
            continue

        usable = [row for row in scored if row[1] == row[1]]
        if usable:
            keep, rule = min(usable, key=lambda row: row[1])[0], "continuity"
        else:
            keep, rule = max(scored, key=lambda row: row[2])[0], "bar-count"
        for copy_id, _score, _bars, index in scored:
            if copy_id != keep:
                drop_index.extend(index.tolist())
        decisions.append({"company_id": company, "day": str(pd.Timestamp(day).date()),
                          "kept_copy": int(keep), "rule": rule, "copies": len(scored)})

    resolved = data.drop(index=drop_index).drop(columns=["_day", "_copy"])
    if synthetic_company:
        resolved = resolved.drop(columns=[company_column])
    by_rule: Counter[str] = Counter(entry["rule"] for entry in decisions)
    return resolved.reset_index(drop=True), {
        "duplicate_sessions": len(decisions),
        "rows_dropped": len(drop_index),
        "resolved_by": dict(by_rule),
        "days": sorted({entry["day"] for entry in decisions}),
    }
