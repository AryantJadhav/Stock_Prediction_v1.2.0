"""Trading-calendar repair for the shared daily corpus.

The corpus (and the `stock_data` minute tables it was built from) carries a
day/month swap on some sessions. Found while building Branch D, evidenced by
minute-bar counts in six always-listed reference stocks (RELIANCE, TCS, INFY,
ITC, SBIN, LT), not by prices:

- 177 "phantom" dates on which only ~3% of stocks have a bar, almost all
  weekends. Every other stock looks missing on them, which breaks every
  feature window that spans one. Removed by the coverage rule below.
- Sessions swapped onto non-trading days, and sessions swapped onto real
  trading days where the two merge into one daily bar -- listed in
  QUARANTINED_DATES with the evidence for each.
- 13 companies with ~170 bars each on phantom dates (the '&' tickers, their
  duplicate '_new' re-ingests, AKZOINDIA, GUJGASLTD, LTIM). Their own dates
  cannot be trusted, so they are excluded rather than patched.

What this cannot fix: in 2020 many sessions were swapped between two REAL
trading days, the swapped session overwriting the real one (bar counts stay
375). Only prices reveal it -- 21 dates in 2020 have a cross-stock median
move above 6%, all on day-of-month <= 12. From 2021 on, every day above 4%
is an identifiable real event, so Branch D's window starts 2021-01-01.

Every rule here is structural (coverage, bar counts, calendar) -- none looks
at returns, so none can select for predictability.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

QUARANTINED_DATES: dict[str, str] = {
    "2020-05-02": "Saturday; full session that belongs to 2020-02-05 (which has no bars)",
    "2020-05-03": "Sunday; full session that belongs to 2020-03-05 (which has no bars)",
    "2020-08-01": "Saturday; full session that belongs to 2020-01-08 (RELIANCE 715 between 987 and 1029)",
    "2024-02-03": "Saturday; the 2024-03-02 special live session (105 bars), swapped",
    "2023-12-11": "435 bars = the real session + the 2023-11-12 Muhurat session; daily close is a month old",
    "2025-01-02": "750 bars = the real session + the 2025-02-01 Budget-day session merged",
    "2026-01-02": "750 bars = the real session + the 2026-02-01 Budget-day session: FUTURE prices",
}


@dataclass(frozen=True)
class QualityReport:
    phantom_dates: int
    quarantined_dates: list[str]
    excluded_stocks: list[str]
    remaining_gap_share: float


def listed_coverage(frame: pd.DataFrame) -> pd.Series:
    """Share of already-listed companies with a bar, per date."""
    present = frame.pivot(index="date", columns="company_id", values="close").sort_index().notna()
    listed = present.cummax()
    return present.sum(axis=1) / listed.sum(axis=1)


def repair(frame: pd.DataFrame, min_coverage: float = 0.5, max_phantom_bars: int = 20,
           quarantine: dict[str, str] = QUARANTINED_DATES) -> tuple[pd.DataFrame, pd.DatetimeIndex, QualityReport]:
    """Return (clean stock frame, trading calendar, report)."""
    coverage = listed_coverage(frame)
    covered = coverage.index[coverage >= min_coverage]
    phantom = coverage.index[coverage < min_coverage]
    bad = pd.DatetimeIndex(pd.to_datetime(list(quarantine)))
    calendar = covered.difference(bad)

    # Quarantined dates are excluded from the count: every company has bars on those.
    on_phantom = frame[frame["date"].isin(phantom)].groupby("company_id").size()
    excluded = sorted(on_phantom.index[on_phantom > max_phantom_bars])
    clean = frame[frame["date"].isin(calendar) & ~frame["company_id"].isin(excluded)]

    wide = clean.pivot(index="date", columns="company_id", values="close").reindex(calendar)
    span = wide.notna().cummax() & wide.notna()[::-1].cummax()[::-1]
    gaps = float((span & wide.isna()).to_numpy().sum() / max(span.to_numpy().sum(), 1))
    report = QualityReport(phantom_dates=len(phantom),
                           quarantined_dates=sorted(str(d.date()) for d in bad.intersection(covered)),
                           excluded_stocks=excluded, remaining_gap_share=gaps)
    return clean.reset_index(drop=True), calendar, report
