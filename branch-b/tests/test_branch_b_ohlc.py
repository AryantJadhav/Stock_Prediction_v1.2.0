"""Tests for graded OHLC envelope repair.

The corpus holds exactly 103 bars out of 243,377,706 whose high/low envelope
fails to contain its own open/close -- every one at 09:15:00 on 2024-06-25, the
opening minute of a single morning, worst error 0.88%. Those are clamped. A bar
that misses by tens of percent is corruption and must still stop the run: this
project deliberately treats bad OHLC as fatal, and blanket-clamping would throw
that guard away.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPEN_MIN = 9 * 60 + 15


def _bars(n: int = 10, company: str = "aco", date: str = "2024-06-25") -> pd.DataFrame:
    start = pd.Timestamp(date) + pd.Timedelta(minutes=_OPEN_MIN)
    return pd.DataFrame({
        "date": [start + pd.Timedelta(minutes=i) for i in range(n)],
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000.0,
        "company_id": company, "symbol": company.upper(), "exchange": "NSE",
        "sector": "IT", "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
    })


# --- severity measurement ---------------------------------------------------

def test_error_is_relative_not_absolute() -> None:
    """Two paise is a rounding artifact on a Rs.30000 stock and a real break on
    a Rs.8 one, so severity must be a fraction of price."""
    from branch_b.data import ohlc_envelope_error

    frame = pd.DataFrame({
        "open": [30000.0, 8.0], "close": [30000.0, 8.0],
        "high": [30001.0, 9.0], "low": [30000.02, 8.02],
    })
    error = ohlc_envelope_error(frame)
    assert error.iloc[0] < 1e-5, "2 paise on Rs.30000 is negligible"
    assert error.iloc[1] > 1e-3, "2 paise on Rs.8 is not"


def test_valid_bars_score_zero() -> None:
    from branch_b.data import ohlc_envelope_error

    assert (ohlc_envelope_error(_bars(5)) == 0).all()


def test_inverted_bar_is_detected() -> None:
    from branch_b.data import ohlc_envelope_error

    frame = pd.DataFrame({"open": [100.0], "close": [100.0], "high": [90.0], "low": [110.0]})
    assert ohlc_envelope_error(frame).iloc[0] > 0.05


# --- repair -----------------------------------------------------------------

def test_small_artifact_is_clamped() -> None:
    """The real shape: low sits just above the open. Widen the envelope to
    contain the body, leaving open/close untouched."""
    from branch_b.data import repair_ohlc_envelope

    frame = _bars(3)
    frame.loc[0, ["open", "high", "low", "close"]] = [238.50, 239.55, 238.52, 239.55]
    repaired, report = repair_ohlc_envelope(frame, tolerance=0.02)

    assert report["repaired_bars"] == 1
    row = repaired.iloc[0]
    assert row["low"] == 238.50, "low should be pulled down to the open"
    assert row["high"] == 239.55
    assert row["open"] == 238.50 and row["close"] == 239.55, "body must not move"


def test_large_violation_still_raises() -> None:
    """The guard that must survive. A 30% miss is not a feed artifact, and
    silently clamping it would manufacture a plausible bar from corrupt input."""
    from branch_b.data import DataValidationError, repair_ohlc_envelope

    frame = _bars(3)
    frame.loc[1, ["open", "high", "low", "close"]] = [100.0, 101.0, 130.0, 100.5]
    with pytest.raises(DataValidationError, match="beyond|more than"):
        repair_ohlc_envelope(frame, tolerance=0.02)


def test_clean_data_is_returned_unchanged() -> None:
    from branch_b.data import repair_ohlc_envelope

    frame = _bars(5)
    repaired, report = repair_ohlc_envelope(frame, tolerance=0.02)
    assert report["repaired_bars"] == 0
    pd.testing.assert_frame_equal(repaired, frame)


def test_tolerance_boundary_is_respected() -> None:
    from branch_b.data import DataValidationError, repair_ohlc_envelope

    frame = _bars(2)
    # low 1% above a body of 100 -> inside a 2% tolerance, outside a 0.5% one.
    frame.loc[0, ["open", "high", "low", "close"]] = [100.0, 101.0, 101.0, 100.0]
    assert repair_ohlc_envelope(frame, tolerance=0.02)[1]["repaired_bars"] == 1
    with pytest.raises(DataValidationError):
        repair_ohlc_envelope(frame, tolerance=0.005)


# --- pipeline integration ---------------------------------------------------

def test_minute_pipeline_survives_an_artifact_bar(tmp_path: Path) -> None:
    """Without the repair this raises and build() discards the whole chunk --
    103 bars costing entire quarters of training data."""
    from branch_b.config import DataConfig
    from branch_b.data import prepare_minute_frame

    config = DataConfig(parquet_path=tmp_path, max_encoder_length=3, max_prediction_length=2)
    frame = _bars(12)
    frame.loc[0, ["open", "high", "low", "close"]] = [238.50, 239.55, 238.52, 239.55]
    result = prepare_minute_frame(frame, config)

    assert len(result) == 12
    assert result["low"].iloc[0] <= result["open"].iloc[0]


def test_daily_resample_repairs_before_aggregating() -> None:
    """The daily high/low are the MAX/MIN across the session, so an artifact
    bar's bad envelope would propagate straight into the daily bar."""
    from branch_b.daily import resample_minute_to_daily

    frame = _bars(20)
    frame.loc[0, ["open", "high", "low", "close"]] = [238.50, 239.55, 238.52, 239.55]
    daily = resample_minute_to_daily(frame)

    row = daily.iloc[0]
    assert row["low"] <= min(row["open"], row["close"])
    assert row["high"] >= max(row["open"], row["close"])


def test_validate_tolerates_artifacts_but_reports_them(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from branch_b.data import ParquetMinuteReader

    directory = tmp_path / "parquet_stocks"
    directory.mkdir()
    frame = _bars(10)
    frame.loc[0, ["open", "high", "low", "close"]] = [238.50, 239.55, 238.52, 239.55]
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), directory / "aco.parquet")

    report = ParquetMinuteReader(directory).validate("2024-12-01", ohlc_tolerance=0.02)
    assert report["ohlc_artifacts_by_company"]["aco"] == 1
    assert report["rows"] == 10


def test_validate_still_fails_on_real_corruption(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from branch_b.data import DataValidationError, ParquetMinuteReader

    directory = tmp_path / "parquet_stocks"
    directory.mkdir()
    frame = _bars(10)
    frame.loc[3, ["open", "high", "low", "close"]] = [100.0, 101.0, 140.0, 100.5]
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), directory / "aco.parquet")

    with pytest.raises(DataValidationError, match="Invalid OHLC"):
        ParquetMinuteReader(directory).validate("2024-12-01", ohlc_tolerance=0.02)


def test_configured_tolerance_covers_the_observed_worst_case() -> None:
    """Guard the calibration: the worst real artifact is 0.88%, so the default
    must sit above it with room, and not so high that corruption slips by."""
    from branch_b.config import DataConfig

    tolerance = DataConfig(parquet_path=".").ohlc_repair_tolerance
    assert tolerance > 0.0088, "would reject the observed 2024-06-25 artifacts"
    assert tolerance <= 0.05, "too permissive to still catch corruption"
