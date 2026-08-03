"""Hand-maintained calendar of real, publicly scheduled RBI events.

RBI's Monetary Policy Committee (MPC) meets six times a year on a schedule the
RBI itself announces roughly one half-year ahead. The dates below are the
*last* day of each 3-day meeting -- the day the rate resolution is actually
announced and the day markets react to -- not the first day the committee
convenes.

Sourced from RBI press releases and financial press coverage (Business
Standard, Zee Business, Outlook Money, CAalley.com) as of 2026-08-01. Where a
meeting was officially rescheduled (the August 2025 meeting moved from
5-7 Aug to 4-6 Aug "due to administrative exigencies"), the rescheduled date
is used.

KNOWN GAP: the FY2026-27 August/October/December 2026 meeting dates had not
been officially announced with exact days as of the last update below (only
month is public). days_to_next_rbi_policy() will silently fall back to
horizon_cap for any date after 2026-06-05 until the calendar is extended with
real dates -- do not trust it blindly past that point.

ADMIN-EDITABLE CALENDAR: rather than editing this file, an operator can keep
RBI dates in a plain CSV (see ``load_rbi_dates``) and pass it via
``--rbi-calendar-csv`` on train/evaluate/tune. The CSV wins over the built-in
tuple below, which then acts purely as a fallback for callers that don't pass
one. This is the intended way to keep the calendar current -- no code change,
no redeploy, and the file is diffable/reviewable like any other data input.
"""
from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

RBI_MPC_DECISION_DATES: tuple[date, ...] = (
    date(2024, 4, 5), date(2024, 6, 7), date(2024, 8, 8),
    date(2024, 10, 9), date(2024, 12, 6), date(2025, 2, 7),
    date(2025, 4, 9), date(2025, 6, 6), date(2025, 8, 6),  # rescheduled from 5-7 Aug
    date(2025, 10, 1),  # meeting held 29 Sep - 1 Oct 2025
    date(2025, 12, 5), date(2026, 2, 6),
    date(2026, 4, 8), date(2026, 6, 5),
    # TODO: Aug/Oct/Dec 2026 MPC dates not yet officially announced as of 2026-08-01.
    date(2027, 2, 5),
)

# The calendar actually in effect for this process. Starts as the built-in
# tuple; set_active_rbi_dates() replaces it when an operator supplies a CSV.
_ACTIVE_RBI_DATES: tuple[date, ...] = RBI_MPC_DECISION_DATES


class RbiCalendarError(ValueError):
    """Raised when an admin-supplied RBI calendar CSV can't be trusted."""


def load_rbi_dates(csv_path: str | Path) -> tuple[date, ...]:
    """Read MPC decision dates from an admin-maintained CSV.

    Expected format -- one ISO date per row, under a ``date`` header. A second
    ``note`` column is allowed (and encouraged) for provenance, and ignored:

        date,note
        2026-08-07,announced in RBI press release 2026-06-05
        2026-10-09,

    Fails loudly rather than silently degrading: an unparsable date, a missing
    ``date`` column, or an empty file all raise. A wrong RBI calendar would
    quietly teach the model the wrong event timing, which is much worse than a
    crash the operator can see and fix.
    """
    path = Path(csv_path)
    if not path.exists():
        raise RbiCalendarError(f"--rbi-calendar-csv does not exist: {path}")
    dates: list[date] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "date" not in {name.strip().lower() for name in reader.fieldnames}:
            raise RbiCalendarError(f"{path} must have a 'date' header column; found {reader.fieldnames}")
        key = next(name for name in reader.fieldnames if name.strip().lower() == "date")
        for line_number, row in enumerate(reader, start=2):
            raw = (row.get(key) or "").strip()
            if not raw:
                continue  # blank spacer rows are fine
            try:
                dates.append(datetime.strptime(raw, "%Y-%m-%d").date())
            except ValueError as error:
                raise RbiCalendarError(
                    f"{path} line {line_number}: {raw!r} is not an ISO date (YYYY-MM-DD)"
                ) from error
    if not dates:
        raise RbiCalendarError(f"{path} contained no dates")
    return tuple(sorted(set(dates)))


def set_active_rbi_dates(dates: tuple[date, ...] | None) -> tuple[date, ...]:
    """Install ``dates`` as the calendar used by the functions below.

    Passing None restores the built-in tuple, so tests and callers that never
    supply a CSV keep the previous behaviour exactly.
    """
    global _ACTIVE_RBI_DATES
    _ACTIVE_RBI_DATES = tuple(sorted(set(dates))) if dates else RBI_MPC_DECISION_DATES
    return _ACTIVE_RBI_DATES


def active_rbi_dates() -> tuple[date, ...]:
    return _ACTIVE_RBI_DATES


def days_to_next_rbi_policy(session_dates: pd.Series, horizon_cap: int = 60) -> pd.Series:
    """Calendar-day count from each date to the next scheduled MPC decision.

    Every entry is public knowledge well in advance of the date it applies
    to, so this is safe to use as a time_varying_known_real (unlike price- or
    news-derived features, nothing here depends on data not yet observed).
    Dates beyond the calendar's coverage (see module docstring) return
    ``horizon_cap`` rather than an error, so a stale calendar degrades
    gracefully instead of crashing training.
    """
    calendar = np.array(sorted(active_rbi_dates()), dtype="datetime64[D]")
    session = pd.to_datetime(session_dates).to_numpy().astype("datetime64[D]")
    idx = np.searchsorted(calendar, session, side="left")
    days = np.full(len(session), float(horizon_cap))
    has_next = idx < len(calendar)
    days[has_next] = (calendar[idx[has_next]] - session[has_next]).astype("timedelta64[D]").astype("float64")
    return pd.Series(np.clip(days, 0, horizon_cap), index=session_dates.index)


def is_rbi_policy_day(session_dates: pd.Series) -> pd.Series:
    """"1" on a scheduled MPC decision date, "0" otherwise. Known in advance.

    Plain object dtype (not pandas "string" dtype), matching how sibling
    categoricals like is_session_open/day_of_week are built in data.py.
    """
    calendar = {d.isoformat() for d in active_rbi_dates()}
    normalized = pd.to_datetime(session_dates).dt.strftime("%Y-%m-%d")
    return normalized.isin(calendar).map({True: "1", False: "0"}).astype(str)
