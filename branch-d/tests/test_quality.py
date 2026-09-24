"""Calendar repair: phantom dates, quarantined sessions, untrustworthy companies."""
from __future__ import annotations

import numpy as np
import pandas as pd

from branch_d.data.quality import listed_coverage, repair


def _frame():
    days = pd.bdate_range("2024-01-01", periods=60)
    rows = [pd.DataFrame({"company_id": f"c{i}", "date": days, "close": 100.0 + np.arange(60)})
            for i in range(20)]
    # c0 carries bars on 25 weekend dates nobody else trades: an unreliable feed
    weekends = pd.date_range("2024-01-06", periods=25, freq="W-SAT")
    rows.append(pd.DataFrame({"company_id": "c0", "date": weekends, "close": 1.0}))
    # c1 on a couple of stray weekend dates only: keep the company, drop the bars
    rows.append(pd.DataFrame({"company_id": "c1", "date": weekends[:2], "close": 1.0}))
    # c19 lists halfway through; its absence before listing is not a gap
    f = pd.concat(rows, ignore_index=True)
    return f[~((f.company_id == "c19") & (f.date < days[30]))], days


def test_phantom_dates_leave_the_calendar():
    frame, days = _frame()
    clean, cal, rep = repair(frame, quarantine={})
    assert list(cal) == list(days)
    assert rep.phantom_dates == 25
    assert (clean.date.dt.dayofweek < 5).all()


def test_unreliable_company_is_excluded_stray_bars_are_just_dropped():
    frame, _ = _frame()
    clean, _, rep = repair(frame, quarantine={})
    assert rep.excluded_stocks == ["c0"]
    assert "c1" in set(clean.company_id)


def test_quarantined_session_is_removed():
    frame, days = _frame()
    bad = str(days[10].date())
    clean, cal, rep = repair(frame, quarantine={bad: "merged sessions"})
    assert days[10] not in cal and days[10] not in set(clean.date)
    assert rep.quarantined_dates == [bad]


def test_late_listing_does_not_count_against_coverage():
    frame, days = _frame()
    cov = listed_coverage(frame[frame.date.isin(days)])
    assert (cov == 1.0).all()


def test_real_gap_is_measured():
    frame, days = _frame()
    frame = frame[~((frame.company_id == "c5") & (frame.date == days[20]))]
    _, _, rep = repair(frame, quarantine={})
    assert rep.remaining_gap_share > 0
