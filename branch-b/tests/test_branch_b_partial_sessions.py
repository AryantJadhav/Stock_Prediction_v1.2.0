"""One bad session must not cost the whole chunk.

A real run produced ZERO shards from its first 35 monthly chunks: every chunk
contained at least one thinly-traded stock with a minute gap, and that raised,
and build() responded by discarding the entire 3.2M-row month. With 6,278,519
gaps spread across all 529 companies, no chunk could ever have survived.

The guarantee that matters -- never stitch a hole shut and pretend the session
is continuous -- is unchanged. Only the blast radius is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPEN_MIN = 9 * 60 + 15


def _make_config(tmp_path: Path):
    from branch_b.config import DataConfig
    return DataConfig(parquet_path=tmp_path, max_encoder_length=5, max_prediction_length=2)


def _session(company: str, date: str, n_minutes: int, *, skip: int | None = None,
             extra_time: str | None = None) -> pd.DataFrame:
    start = pd.Timestamp(date) + pd.Timedelta(minutes=_OPEN_MIN)
    offsets = [i for i in range(n_minutes) if i != skip]
    stamps = [start + pd.Timedelta(minutes=i) for i in offsets]
    if extra_time is not None:
        stamps.append(pd.Timestamp(f"{date} {extra_time}"))
    return pd.DataFrame({
        "date": stamps, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 1000.0, "company_id": company, "symbol": company.upper(),
        "exchange": "NSE", "sector": "IT", "industry": "Software",
        "sub_industry": "SaaS", "market_cap": 5e9,
    })


# --- gapped sessions --------------------------------------------------------

def test_one_gapped_session_does_not_destroy_the_others(tmp_path: Path) -> None:
    from branch_b.data import prepare_minute_frame

    frame = pd.concat([
        _session("good_a", "2024-01-02", 20),
        _session("gappy", "2024-01-02", 20, skip=7),      # the offender
        _session("good_b", "2024-01-02", 20),
    ], ignore_index=True)

    with pytest.warns(UserWarning, match="Dropped 1 of 3 sessions"):
        result = prepare_minute_frame(frame, _make_config(tmp_path))

    assert set(result["company_id"]) == {"good_a", "good_b"}, "healthy stocks were discarded"
    assert len(result) == 40


def test_the_gapped_session_is_removed_not_stitched(tmp_path: Path) -> None:
    """The original guarantee. A hole must never be closed up so the session
    merely LOOKS continuous -- that would fabricate price history."""
    from branch_b.data import prepare_minute_frame

    frame = pd.concat([
        _session("good", "2024-01-02", 20),
        _session("gappy", "2024-01-02", 20, skip=7),
    ], ignore_index=True)
    with pytest.warns(UserWarning):
        result = prepare_minute_frame(frame, _make_config(tmp_path))

    assert "gappy" not in set(result["company_id"])
    # Every surviving session is genuinely contiguous.
    for _, part in result.groupby("series_id"):
        assert (part.sort_values("time_idx")["time_idx"].diff().dropna() == 1).all()


def test_only_the_affected_day_is_dropped(tmp_path: Path) -> None:
    """A company with one bad day keeps its good days."""
    from branch_b.data import prepare_minute_frame

    frame = pd.concat([
        _session("aco", "2024-01-02", 20),            # clean
        _session("aco", "2024-01-03", 20, skip=9),    # gapped
        _session("aco", "2024-01-04", 20),            # clean
    ], ignore_index=True)
    with pytest.warns(UserWarning):
        result = prepare_minute_frame(frame, _make_config(tmp_path))

    assert set(result["session_date"]) == {"2024-01-02", "2024-01-04"}


def test_raises_only_when_nothing_survives(tmp_path: Path) -> None:
    from branch_b.data import DataValidationError, prepare_minute_frame

    frame = _session("aco", "2024-01-02", 20, skip=7)
    with pytest.raises(DataValidationError, match="nothing is left"):
        with pytest.warns(UserWarning):
            prepare_minute_frame(frame, _make_config(tmp_path))


def test_clean_data_emits_no_warning(tmp_path: Path) -> None:
    import warnings as warnings_module
    from branch_b.data import prepare_minute_frame

    frame = pd.concat([_session("aco", "2024-01-02", 20),
                       _session("bco", "2024-01-02", 20)], ignore_index=True)
    with warnings_module.catch_warnings(record=True) as caught:
        warnings_module.simplefilter("always")
        result = prepare_minute_frame(frame, _make_config(tmp_path))
    assert not [w for w in caught if "Dropped" in str(w.message)]
    assert len(result) == 40


# --- out-of-session bars ----------------------------------------------------

def test_after_hours_bars_are_dropped_with_a_warning(tmp_path: Path) -> None:
    """133,079 real bars sit at 18:15-18:41 -- hours after the 15:30 close,
    across 489 of 529 stocks. Fatal before; now dropped and announced."""
    from branch_b.data import prepare_minute_frame

    frame = pd.concat([
        _session("aco", "2024-01-02", 20, extra_time="18:17:00"),
        _session("bco", "2024-01-02", 20),
    ], ignore_index=True)

    with pytest.warns(UserWarning, match="outside the configured session"):
        result = prepare_minute_frame(frame, _make_config(tmp_path))

    assert len(result) == 40, "only the after-hours bar should go"
    assert result["minutes_to_close"].min() >= 0
    assert set(result["company_id"]) == {"aco", "bco"}, "the clean stock survived"


def test_warning_names_the_offending_times(tmp_path: Path) -> None:
    """The original design refused to filter silently. It still does not --
    the warning says what was dropped and how to keep it instead."""
    from branch_b.data import prepare_minute_frame

    frame = _session("aco", "2024-01-02", 20, extra_time="18:17:00")
    with pytest.warns(UserWarning, match="18:17"):
        prepare_minute_frame(frame, _make_config(tmp_path))


def test_raises_when_every_row_is_out_of_session(tmp_path: Path) -> None:
    from branch_b.data import DataValidationError, prepare_minute_frame

    frame = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02 18:17:00", "2024-01-02 18:18:00"]),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0,
        "company_id": "aco", "symbol": "ACO", "exchange": "NSE", "sector": "IT",
        "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
    })
    with pytest.raises(DataValidationError, match="outside the configured session hours"):
        with pytest.warns(UserWarning):
            prepare_minute_frame(frame, _make_config(tmp_path))
