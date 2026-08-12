"""Tests for in-pipeline resolution of doubly-ingested sessions.

452 of 529 exported stocks carry two complete recordings of 2025-01-02 and
2026-01-02, with different prices. These are handled in the pipeline rather
than by editing the source database, so the raw export keeps both copies and
the fix stays versioned and reversible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPEN_MIN = 9 * 60 + 15


def _session(company: str, date: str, n_minutes: int, base: float) -> pd.DataFrame:
    """One session whose prices sit flat at `base`."""
    start = pd.Timestamp(date) + pd.Timedelta(minutes=_OPEN_MIN)
    stamps = [start + pd.Timedelta(minutes=i) for i in range(n_minutes)]
    return pd.DataFrame({
        "date": stamps, "open": base, "high": base * 1.001, "low": base * 0.999,
        "close": base, "volume": 1000.0, "company_id": company, "symbol": company.upper(),
        "exchange": "NSE", "sector": "IT", "industry": "Software",
        "sub_industry": "SaaS", "market_cap": 5e9,
    })


def _corpus(company: str, duplicate_base_a: float, duplicate_base_b: float,
            neighbour: float = 100.0, bars_a: int = 30, bars_b: int = 30) -> pd.DataFrame:
    """Three sessions, the middle one recorded twice at two price levels."""
    return pd.concat([
        _session(company, "2024-01-02", 30, neighbour),
        _session(company, "2024-01-03", bars_a, duplicate_base_a),
        _session(company, "2024-01-03", bars_b, duplicate_base_b),
        _session(company, "2024-01-04", 30, neighbour),
    ], ignore_index=True)


# --- the core rule ----------------------------------------------------------

def test_keeps_the_copy_continuous_with_its_neighbours() -> None:
    from branch_b.data import resolve_duplicate_bars

    # Neighbours sit at 100. Copy A matches them; copy B is 30% below.
    frame = _corpus("aco", duplicate_base_a=101.0, duplicate_base_b=70.0)
    resolved, report = resolve_duplicate_bars(frame)

    assert report["duplicate_sessions"] == 1
    assert report["resolved_by"] == {"continuity": 1}
    assert not resolved.duplicated(["company_id", "date"]).any()
    day = resolved[resolved["date"].dt.date == pd.Timestamp("2024-01-03").date()]
    assert len(day) == 30
    np.testing.assert_allclose(day["close"].iloc[0], 101.0)


def test_keeps_the_LOWER_copy_when_that_is_the_continuous_one() -> None:
    """The decisive case. A blanket "keep the higher prices" rule is wrong for
    37% of the real corpus (327 of 879 stock-days): in split/bonus-adjusted
    names the continuous copy is the lower one, and the higher copy is an
    unadjusted series that would be silently substituted for the real one."""
    from branch_b.data import resolve_duplicate_bars

    # Neighbours at 100. The HIGHER copy (140) is the intruder here.
    frame = _corpus("bajfinance", duplicate_base_a=140.0, duplicate_base_b=99.5)
    resolved, report = resolve_duplicate_bars(frame)

    day = resolved[resolved["date"].dt.date == pd.Timestamp("2024-01-03").date()]
    np.testing.assert_allclose(day["close"].iloc[0], 99.5)
    assert report["resolved_by"] == {"continuity": 1}


def test_untouched_when_there_are_no_duplicates() -> None:
    from branch_b.data import resolve_duplicate_bars

    frame = pd.concat([_session("aco", "2024-01-02", 30, 100.0),
                       _session("aco", "2024-01-03", 30, 101.0)], ignore_index=True)
    resolved, report = resolve_duplicate_bars(frame)
    assert report["duplicate_sessions"] == 0
    pd.testing.assert_frame_equal(resolved, frame)


def test_falls_back_to_bar_count_without_a_neighbour() -> None:
    """A duplicated day at the very edge of a chunk has nothing to join to.
    The fallback must be deterministic and must say which rule fired."""
    from branch_b.data import resolve_duplicate_bars

    frame = pd.concat([
        _session("aco", "2024-01-03", 12, 100.0),
        _session("aco", "2024-01-03", 30, 70.0),
    ], ignore_index=True)
    resolved, report = resolve_duplicate_bars(frame)

    assert report["resolved_by"] == {"bar-count": 1}
    assert len(resolved) == 30, "the fuller copy should win when continuity is unknowable"


def test_resolves_each_company_independently() -> None:
    from branch_b.data import resolve_duplicate_bars

    frame = pd.concat([
        _corpus("aco", duplicate_base_a=101.0, duplicate_base_b=70.0),
        _corpus("bco", duplicate_base_a=140.0, duplicate_base_b=99.5),
    ], ignore_index=True)
    resolved, report = resolve_duplicate_bars(frame)

    assert report["duplicate_sessions"] == 2
    target = pd.Timestamp("2024-01-03").date()
    aco = resolved[(resolved.company_id == "aco") & (resolved["date"].dt.date == target)]
    bco = resolved[(resolved.company_id == "bco") & (resolved["date"].dt.date == target)]
    np.testing.assert_allclose(aco["close"].iloc[0], 101.0)   # higher kept
    np.testing.assert_allclose(bco["close"].iloc[0], 99.5)    # lower kept
    assert not resolved.duplicated(["company_id", "date"]).any()


# --- integration with the two pipelines -------------------------------------

def test_minute_pipeline_survives_a_duplicated_session(tmp_path: Path) -> None:
    """Without this, the repeated time_idx raises and build() discards the whole
    three-month chunk -- one bad day costing a quarter of training data."""
    from branch_b.config import DataConfig
    from branch_b.data import prepare_minute_frame

    config = DataConfig(parquet_path=tmp_path, max_encoder_length=5, max_prediction_length=2)
    frame = _corpus("aco", duplicate_base_a=101.0, duplicate_base_b=70.0)
    result = prepare_minute_frame(frame, config)   # must not raise

    day = result[result["session_date"] == "2024-01-03"]
    assert len(day) == 30
    assert day["time_idx"].is_unique
    np.testing.assert_allclose(day["close"].iloc[0], 101.0)


def test_daily_resample_does_not_double_volume() -> None:
    """Volume is SUMMED when resampling, so an unresolved duplicate would report
    double the day's real volume and take high/low across two price series --
    quietly wrong rather than loudly broken."""
    from branch_b.daily import resample_minute_to_daily

    frame = _corpus("aco", duplicate_base_a=101.0, duplicate_base_b=70.0)
    daily = resample_minute_to_daily(frame)

    target = pd.Timestamp("2024-01-03")
    row = daily[daily["date"] == target].iloc[0]
    assert row["volume"] == 30 * 1000.0, "volume was double-counted"
    # high/low must come from the kept series only, not span both.
    assert row["low"] > 100.0, "low leaked in from the discarded copy"
    assert len(daily) == 3, "one row per trading day"


def test_validate_reports_duplicates_instead_of_aborting(tmp_path: Path) -> None:
    """Same treatment as minute gaps: counted and surfaced, not fatal, because
    the builder can now handle them. Genuine corruption still hard-fails."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from branch_b.data import ParquetMinuteReader

    directory = tmp_path / "parquet_stocks"
    directory.mkdir()
    frame = _corpus("aco", duplicate_base_a=101.0, duplicate_base_b=70.0)
    frame = frame.sort_values(["company_id", "date"], kind="stable")
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False),
                   directory / "aco.parquet")

    report = ParquetMinuteReader(directory).validate("2024-06-01")
    assert report["duplicate_bars_by_company"]["aco"] == 30
    assert report["rows"] == len(frame)


def test_out_of_order_data_still_hard_fails(tmp_path: Path) -> None:
    """Tolerating duplicates must not weaken the ordering guarantee -- these are
    different faults with different fixes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from branch_b.data import DataValidationError, ParquetMinuteReader

    directory = tmp_path / "parquet_stocks"
    directory.mkdir()
    frame = pd.concat([_session("aco", "2024-01-03", 10, 100.0),
                       _session("aco", "2024-01-02", 10, 100.0)], ignore_index=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False),
                   directory / "aco.parquet")

    with pytest.raises(DataValidationError, match="not strictly ordered"):
        ParquetMinuteReader(directory).validate("2024-06-01")
