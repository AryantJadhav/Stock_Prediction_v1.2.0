"""Regression tests for the six branch_b bug fixes.

Run with:
    cd branch-b
    pytest tests/test_branch_b.py -v
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from unittest.mock import patch

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

# Use a small window so synthetic frames don't need 300 rows per session.
_ENC = 10   # max_encoder_length override
_HOR = 5    # max_prediction_length override
_REQUIRED = _ENC + _HOR  # 15 rows per session

# NSE session open = 9:15 → 555 min since midnight
_OPEN_MIN = 9 * 60 + 15      # 555
_CLOSE_MIN = 15 * 60 + 29    # 929


def _make_config(tmp_path: Path, *, allow_minutes_after_close: int = 0):
    """DataConfig pointing at tmp_path with small windows."""
    from branch_b.config import DataConfig
    return DataConfig(
        parquet_path=tmp_path,
        max_encoder_length=_ENC,
        max_prediction_length=_HOR,
        allow_minutes_after_close=allow_minutes_after_close,
    )


def _base_row(company: str, ts: pd.Timestamp) -> dict:
    """A single valid OHLCV row."""
    return {
        "date": ts,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 1000.0,
        "company_id": company, "symbol": company,
        "exchange": "NSE", "sector": "IT",
        "industry": "Software", "sub_industry": "SaaS",
        "market_cap": 5e9,
    }


def _session_rows(company: str, date: str, n_minutes: int,
                  start_offset: int = 0, skip_minute: int | None = None,
                  extra_minute: int | None = None) -> list[dict]:
    """
    Generate `n_minutes` consecutive bars for one (company, date) session,
    starting at session_open + start_offset minutes.

    skip_minute: if set, omit the bar at that 0-based offset into the session.
                 The offset used for the timestamp is the loop variable i (not
                 a 'generated' counter), so skipping index 5 produces a real
                 gap between timestamps: ...+4, +6, +7, ... instead of +4,+5.
    extra_minute: if set, append one extra bar at session_open + extra_minute.
    """
    base = pd.Timestamp(f"{date} 09:15:00")
    rows = []
    count = 0
    # Iterate over enough indices to collect n_minutes rows, skipping one if needed.
    for i in range(n_minutes + (1 if skip_minute is not None else 0)):
        if skip_minute is not None and i == skip_minute:
            continue   # leave a gap in the timestamp sequence at this offset
        ts = base + pd.Timedelta(minutes=start_offset + i)
        rows.append(_base_row(company, ts))
        count += 1
        if count >= n_minutes:
            break
    if extra_minute is not None:
        ts = base + pd.Timedelta(minutes=extra_minute)
        rows.append(_base_row(company, ts))
    return rows


def _write_parquet(rows: list[dict], path: Path, *, row_group_size: int = 2) -> Path:
    """Write rows to a Parquet file at path; row_group_size controls split points."""
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


# ---------------------------------------------------------------------------
# Test 1 — validate() detects out-of-order / duplicate timestamps
#          even when batches are split across row groups.
# ---------------------------------------------------------------------------

def test_validate_forces_single_threaded_scan(tmp_path: Path) -> None:
    """
    validate() must request use_threads=False from the underlying Arrow
    scanner, regardless of the reader's other scanners (read_period,
    categorical_manifest) which stay threaded for performance.

    This directly tests the *mechanism* of the fix. A behavioural test that
    only feeds validate() out-of-order rows is not sufficient here: on a
    small, single-file, single-process fixture PyArrow's threaded scanner
    tends to still return batches in a deterministic order, so such a test
    would pass identically whether or not use_threads=False is actually
    passed (verified via mutation testing — reverting the fix did not make
    that style of test fail). Asserting on the call arguments instead makes
    this test fail deterministically if the fix regresses.
    """
    from branch_b.data import ParquetMinuteReader

    rows = [
        _base_row("COMP_A", pd.Timestamp("2024-01-02 09:15:00")),
        _base_row("COMP_A", pd.Timestamp("2024-01-02 09:16:00")),
    ]
    parquet_file = tmp_path / "data.parquet"
    _write_parquet(rows, parquet_file, row_group_size=1)

    reader = ParquetMinuteReader(parquet_file, batch_size=1)

    # pyarrow's FileSystemDataset is a Cython extension type — its `scanner`
    # attribute is read-only and can't be patched directly. Instead, spy on
    # ParquetMinuteReader._scanner (a plain Python instance method), which is
    # exactly the call site that decides use_threads for validate().
    real_scanner = reader._scanner
    with patch.object(reader, "_scanner", wraps=real_scanner) as spy:
        reader.validate("2024-12-31")

    assert spy.called, "validate() should invoke self._scanner(...)"
    threaded_flags = [call.kwargs.get("use_threads") for call in spy.call_args_list]
    assert all(flag is False for flag in threaded_flags), (
        f"validate() must call self._scanner(..., use_threads=False); got {threaded_flags}"
    )


def test_validate_detects_out_of_order_batches(tmp_path: Path) -> None:
    """
    A dataset where a company's second batch contains a timestamp <= its first
    must raise DataValidationError from validate(), proving the per-company
    ordering/continuity logic itself is correct once batches are guaranteed
    to arrive in order (see test_validate_forces_single_threaded_scan for the
    mechanism that guarantees that ordering).
    """
    from branch_b.data import DataValidationError, ParquetMinuteReader

    # Two clean bars then a *duplicate* of the first bar -> out of order.
    base = pd.Timestamp("2024-01-02 09:15:00")
    rows = [
        _base_row("COMP_A", base),
        _base_row("COMP_A", base + pd.Timedelta(minutes=1)),
        # Duplicate / backwards: same timestamp as the very first bar.
        _base_row("COMP_A", base),
    ]
    parquet_file = tmp_path / "data.parquet"
    # row_group_size=1 guarantees the duplicate lands in a different batch.
    _write_parquet(rows, parquet_file, row_group_size=1)

    reader = ParquetMinuteReader(parquet_file, batch_size=1)
    with pytest.raises(DataValidationError, match="not strictly ordered|strictly ordered"):
        reader.validate("2024-12-31")


# ---------------------------------------------------------------------------
# Test 2 — allow_minutes_after_close controls late-bar acceptance
# ---------------------------------------------------------------------------

def test_allow_minutes_after_close(tmp_path: Path) -> None:
    """
    A bar at session_close_minute + 1 must:
    - raise DataValidationError when allow_minutes_after_close=0 (default)
    - succeed when allow_minutes_after_close=1
    - produce minutes_to_close == -1 for that row

    We use a tiny synthetic session (open=09:15, close=09:17) so that a full
    contiguous run of bars up to 09:18 exercises only the boundary check and
    not the continuity check (which would fire on the big 09:15->15:30 jump).
    """
    from branch_b.config import DataConfig
    from branch_b.data import DataValidationError, prepare_minute_frame

    # Tiny session: open=09:15 (555 min), close=09:17 (557 min).
    # Bars at 09:15, 09:16, 09:17, 09:18 — four *contiguous* minutes so the
    # vectorized continuity check never fires.
    OPEN  = 9 * 60 + 15   # 555
    CLOSE = 9 * 60 + 17   # 557  (09:17)

    base = pd.Timestamp("2024-01-02 09:15:00")
    rows = [_base_row("COMP_A", base + pd.Timedelta(minutes=i)) for i in range(4)]
    frame = pd.DataFrame(rows)
    # 09:18 is 1 minute past session_close_minute (09:17)
    late_ts = pd.Timestamp("2024-01-02 09:18:00")

    strict_cfg = DataConfig(
        tmp_path, max_encoder_length=_ENC, max_prediction_length=_HOR,
        session_open_minute=OPEN, session_close_minute=CLOSE,
        allow_minutes_after_close=0,
    )
    tolerant_cfg = DataConfig(
        tmp_path, max_encoder_length=_ENC, max_prediction_length=_HOR,
        session_open_minute=OPEN, session_close_minute=CLOSE,
        allow_minutes_after_close=1,
    )

    # Default (strict): 09:18 is 1 min past close. It used to raise; it is now
    # dropped with a warning instead. The behaviour that matters is unchanged --
    # the bar does not silently enter the model, and the operator is told to
    # widen session_close_minute if it is real. What changed is the blast
    # radius: raising here discarded the caller's whole chunk, which with
    # 133,079 such bars across 489 of 529 stocks meant never training at all.
    with pytest.warns(UserWarning, match="outside the configured session"):
        strict_result = prepare_minute_frame(frame, strict_cfg)
    assert late_ts not in set(strict_result["date"]), "late bar must not be kept"
    assert len(strict_result) == 3, "the three in-session bars must survive"

    # Tolerant: must succeed; 09:18 bar should carry minutes_to_close == -1.
    result = prepare_minute_frame(frame, tolerant_cfg)
    late_bar = result[result["date"] == late_ts]
    assert len(late_bar) == 1, "Late bar should be present in the output"
    assert int(late_bar["minutes_to_close"].iloc[0]) == -1, (
        "minutes_to_close for a 09:18 bar should be -1 when session_close_minute=09:17"
    )


# ---------------------------------------------------------------------------
# Test 3 — filter_complete_sessions drops short sessions symmetrically
# ---------------------------------------------------------------------------

def test_filter_complete_sessions_parity(tmp_path: Path) -> None:
    """
    Given two sessions — one with >= required_session_rows rows and one shorter —
    filter_complete_sessions() must keep only the long one, and build_tft_dataset()
    on the same raw frame must produce a dataset containing only rows from the
    retained session.
    """
    from branch_b.config import DataConfig
    from branch_b.data import (
        DataValidationError,
        filter_complete_sessions,
        prepare_minute_frame,
    )

    config = DataConfig(tmp_path, max_encoder_length=_ENC, max_prediction_length=_HOR)

    long_rows  = _session_rows("LONG",  "2024-01-02", _REQUIRED)      # exactly enough
    short_rows = _session_rows("SHORT", "2024-01-02", _REQUIRED - 1)  # one too few

    frame = pd.DataFrame(long_rows + short_rows)
    prepared = prepare_minute_frame(frame, config)

    result = filter_complete_sessions(prepared, config)

    retained_series = result["series_id"].unique()
    assert len(retained_series) == 1, "Only the long session should be retained"
    assert "LONG" in retained_series[0], "Retained session should be LONG"
    assert all("SHORT" not in s for s in retained_series), "SHORT session must be dropped"

    # Calling filter_complete_sessions on a frame where ALL sessions are short
    # should raise DataValidationError, not silently return empty.
    short_only = pd.DataFrame(short_rows)
    short_prepared = prepare_minute_frame(short_only, config)
    with pytest.raises(DataValidationError, match="No session"):
        filter_complete_sessions(short_prepared, config)


# ---------------------------------------------------------------------------
# Test 4 — select_categorical_encoders prefers checkpoint encoders
# ---------------------------------------------------------------------------

def test_evaluate_reuses_checkpoint_encoders(tmp_path: Path) -> None:
    """
    select_categorical_encoders() must:
    - return checkpoint's encoders when dataset_parameters contains them
    - fall back with a UserWarning when dataset_parameters has no encoders key
    """
    from branch_b.evaluate import select_categorical_encoders

    sentinel = {"company_id": object()}  # unique object to test identity

    # --- Case 1: checkpoint has encoders -> return them directly ---
    model_with = MagicMock()
    model_with.dataset_parameters = {"categorical_encoders": sentinel}

    reader_mock = MagicMock()  # should NOT be called
    result = select_categorical_encoders(model_with, reader_mock)
    assert result is sentinel, "Should return the checkpoint's encoders unchanged"
    reader_mock.categorical_manifest.assert_not_called()

    # --- Case 2: checkpoint has no encoders -> fallback + UserWarning ---
    model_without = MagicMock()
    model_without.dataset_parameters = {}   # key absent

    fallback_encoders = {"company_id": object()}
    reader_fallback = MagicMock()
    reader_fallback.categorical_manifest.return_value = {
        cat: [] for cat in [
            "company_id", "symbol", "sector", "industry",
            "sub_industry", "exchange", "market_cap_bucket",
            "minute_of_day", "day_of_week", "is_session_open",
        ]
    }

    # Patch make_categorical_encoders so we don't need a real manifest.
    import branch_b.evaluate as ev_module
    original = ev_module.make_categorical_encoders
    try:
        ev_module.make_categorical_encoders = lambda _manifest: fallback_encoders
        with pytest.warns(UserWarning, match="no stored categorical_encoders"):
            result2 = select_categorical_encoders(model_without, reader_fallback)
    finally:
        ev_module.make_categorical_encoders = original

    assert result2 is fallback_encoders, "Fallback should return make_categorical_encoders result"

    # --- Case 3: dataset_parameters is None (edge case) ---
    model_none = MagicMock()
    model_none.dataset_parameters = None

    try:
        ev_module.make_categorical_encoders = lambda _manifest: fallback_encoders
        with pytest.warns(UserWarning):
            result3 = select_categorical_encoders(model_none, reader_fallback)
    finally:
        ev_module.make_categorical_encoders = original

    assert result3 is fallback_encoders


# ---------------------------------------------------------------------------
# Test 5 — "seasonal_naive" keys must not appear in evaluate.py
# ---------------------------------------------------------------------------

def test_naive_metric_keys_renamed() -> None:
    """
    evaluate.py must not contain the old metric key names
    'seasonal_naive_mae' or 'seasonal_naive_rmse' anywhere in its source.
    The persistence baseline is now reported as 'naive_mae' / 'naive_rmse'.
    """
    evaluate_src = Path(__file__).parent.parent / "branch_b" / "evaluate.py"
    text = evaluate_src.read_text(encoding="utf-8")

    assert "seasonal_naive_mae" not in text, (
        "'seasonal_naive_mae' still present in evaluate.py — key not renamed"
    )
    assert "seasonal_naive_rmse" not in text, (
        "'seasonal_naive_rmse' still present in evaluate.py — key not renamed"
    )
    assert "naive_mae" in text, "Expected key 'naive_mae' not found in evaluate.py"
    assert "naive_rmse" in text, "Expected key 'naive_rmse' not found in evaluate.py"


# ---------------------------------------------------------------------------
# Test 6a — prepare_minute_frame() detects a gap in time_idx (vectorized)
# ---------------------------------------------------------------------------

def test_prepare_minute_frame_detects_gap_vectorized(tmp_path: Path) -> None:
    """
    A session with a missing minute bar must never reach the model: the
    vectorized check still detects it and the session is discarded, never
    stitched shut.

    What changed is scope, not strictness. The gapped session is now dropped
    individually instead of raising for the whole frame -- with 6,278,519 gaps
    spread across all 529 companies, one thinly-traded stock was taking out
    every 3.2M-row monthly chunk, and a real run produced zero shards from 35
    chunks. When the gapped session is the ONLY one, as here, there is nothing
    left and it still raises. Coverage of the mixed case lives in
    test_branch_b_partial_sessions.py.
    """
    from branch_b.data import DataValidationError, prepare_minute_frame

    config = _make_config(tmp_path)

    # 20 bars with bar at offset 5 removed -> gap between minute 4 and minute 6.
    rows = _session_rows("COMP_A", "2024-01-02", n_minutes=20, skip_minute=5)
    frame = pd.DataFrame(rows)

    with pytest.raises(DataValidationError, match="nothing is left to build from"):
        with pytest.warns(UserWarning, match="missing or duplicate minute bar"):
            prepare_minute_frame(frame, config)


# ---------------------------------------------------------------------------
# Test 6b — prepare_minute_frame() does NOT raise on clean contiguous data
# ---------------------------------------------------------------------------

def test_prepare_minute_frame_no_false_positive(tmp_path: Path) -> None:
    """
    A perfectly contiguous session must not trigger the continuity check —
    no DataValidationError should be raised.
    """
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)

    rows = _session_rows("COMP_A", "2024-01-02", n_minutes=20)
    frame = pd.DataFrame(rows)

    result = prepare_minute_frame(frame, config)
    assert len(result) == 20, "All 20 rows should be present in a clean session"
    # time_idx must be strictly increasing by 1 within the single series.
    diffs = result.sort_values("date")["time_idx"].diff().dropna()
    assert (diffs == 1).all(), "time_idx must step by exactly 1 for each bar"


# ---------------------------------------------------------------------------
# Test 7 — RBI MPC calendar (branch_b.calendars)
# ---------------------------------------------------------------------------

def test_days_to_next_rbi_policy_known_dates() -> None:
    """
    On a known MPC decision date, days_to_next_rbi_policy() must return 0 and
    is_rbi_policy_day() must return "1". The day before must return 1 / "0".
    """
    from branch_b.calendars import days_to_next_rbi_policy, is_rbi_policy_day

    dates = pd.Series(pd.to_datetime(["2024-04-04", "2024-04-05", "2024-04-06"]))

    days = days_to_next_rbi_policy(dates)
    assert days.iloc[0] == 1, "One day before a decision date should read 1"
    assert days.iloc[1] == 0, "On the decision date itself should read 0"
    assert days.iloc[2] > 0, "The day after should count toward the *next* meeting"

    flags = is_rbi_policy_day(dates)
    assert list(flags) == ["0", "1", "0"], "Only the exact decision date should be flagged"


def test_days_to_next_rbi_policy_caps_beyond_calendar_coverage() -> None:
    """
    A date far beyond the calendar's last known entry must fall back to
    horizon_cap rather than erroring or returning a huge/negative number.
    """
    from branch_b.calendars import days_to_next_rbi_policy

    far_future = pd.Series(pd.to_datetime(["2099-01-01"]))
    result = days_to_next_rbi_policy(far_future, horizon_cap=60)
    assert result.iloc[0] == 60, "Beyond calendar coverage must clamp to horizon_cap"


def test_days_to_next_rbi_policy_preserves_index() -> None:
    """A non-default index on the input must be preserved on the output (see
    covariates.attach_calendar_covariates, which relies on this for alignment)."""
    from branch_b.calendars import days_to_next_rbi_policy

    dates = pd.Series(pd.to_datetime(["2024-04-05", "2024-04-06"]), index=[7, 42])
    result = days_to_next_rbi_policy(dates)
    assert list(result.index) == [7, 42]


# ---------------------------------------------------------------------------
# Test 8 — VIX / GDELT covariate joins (branch_b.covariates)
# ---------------------------------------------------------------------------

def _write_vix_csv(tmp_path: Path) -> Path:
    path = tmp_path / "VIX.csv"
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "Open": [15.0, 16.0, 17.0], "High": [15.0, 16.0, 17.0],
        "Low": [15.0, 16.0, 17.0], "Close": [15.0, 16.0, 17.0],
        "Volume": [0, 0, 0], "Dividends": [0.0, 0.0, 0.0], "Stock Splits": [0.0, 0.0, 0.0],
    }).to_csv(path, index=False)
    return path


def test_load_vix_daily_lags_by_one_day(tmp_path: Path) -> None:
    """A session on date T must see date T-1's VIX close, never date T's own."""
    from branch_b.covariates import VIX_COLUMN, load_vix_daily

    vix = load_vix_daily(_write_vix_csv(tmp_path))
    lookup = vix.set_index("date")[VIX_COLUMN]
    assert lookup[pd.Timestamp("2024-01-02")] == 15.0, "Jan 2 should see Jan 1's close (15.0)"
    assert lookup[pd.Timestamp("2024-01-03")] == 16.0, "Jan 3 should see Jan 2's close (16.0)"
    assert pd.isna(lookup[pd.Timestamp("2024-01-01")]), "First day has no prior close to lag from"


def test_load_vix_daily_missing_file_raises(tmp_path: Path) -> None:
    from branch_b.covariates import load_vix_daily

    with pytest.raises(FileNotFoundError):
        load_vix_daily(tmp_path / "does_not_exist.csv")


def test_load_vix_daily_none_disables_covariate() -> None:
    from branch_b.covariates import load_vix_daily

    assert load_vix_daily(None) is None


def _minimal_prepared_frame(symbols: list[str], session_date: str) -> pd.DataFrame:
    """A frame shaped like prepare_minute_frame()'s output, but minimal --
    just what attach_calendar_covariates() reads (session_date, symbol)."""
    return pd.DataFrame({"symbol": symbols, "session_date": [session_date] * len(symbols)})


def test_attach_calendar_covariates_defaults_when_disabled() -> None:
    """With vix_daily=None and events_dir=None, every calendar column must
    still exist (fixed schema) and be numerically neutral, not crash/NaN."""
    from branch_b.covariates import CALENDAR_KNOWN_REALS, attach_calendar_covariates

    frame = _minimal_prepared_frame(["RELIANCE", "SOME_OTHER_CO"], "2024-04-05")
    out, coverage = attach_calendar_covariates(frame, vix_daily=None, events_dir=None)

    for column in CALENDAR_KNOWN_REALS:
        assert column in out.columns, f"{column} must always be present regardless of config"
        assert out[column].notna().all(), f"{column} must never be NaN"
    assert coverage["symbols_with_event_data"] == 0
    # 2024-04-05 is a real MPC decision date (see calendars.py) -- exercised here
    # via the always-on RBI branch even though VIX/events are both disabled.
    assert (out["is_rbi_policy_day"] == "1").all()
    assert (out["days_to_next_rbi_policy"] == 0).all()


def test_attach_calendar_covariates_events_missing_symbol_defaults_neutral(tmp_path: Path) -> None:
    """A symbol with no {SYMBOL}_gdelt_events_daily.csv on disk must default to
    0 (neutral) event features rather than raising -- see module docstring on
    GDELT's currently sparse (2-symbol) coverage."""
    from branch_b.covariates import EVENT_COLUMNS, attach_calendar_covariates

    events_dir = tmp_path / "events"
    events_dir.mkdir()
    frame = _minimal_prepared_frame(["NO_GDELT_FILE_FOR_ME"], "2024-04-05")

    out, coverage = attach_calendar_covariates(frame, vix_daily=None, events_dir=events_dir)

    assert coverage["symbols_with_event_data"] == 0
    for column in EVENT_COLUMNS:
        assert (out[column] == 0.0).all()


def test_attach_calendar_covariates_events_real_symbol_lags_by_one_day(tmp_path: Path) -> None:
    """A symbol *with* a GDELT file must see yesterday's event_count, not today's."""
    from branch_b.covariates import attach_calendar_covariates

    events_dir = tmp_path / "events"
    events_dir.mkdir()
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02"],
        "event_count": [3, 9], "goldstein_mean": [1.0, -2.0], "tone_mean": [0.5, -0.5],
    }).to_csv(events_dir / "TESTCO_gdelt_events_daily.csv", index=False)

    frame = _minimal_prepared_frame(["testco"], "2024-01-02")  # lowercase on purpose: filename is upper()'d
    out, coverage = attach_calendar_covariates(frame, vix_daily=None, events_dir=events_dir)

    assert coverage["symbols_with_event_data"] == 1
    assert out["event_count_prev"].iloc[0] == 3, "Jan 2 session should see Jan 1's event_count (3), not Jan 2's (9)"


def test_attach_calendar_covariates_is_idempotent() -> None:
    """Calling attach_calendar_covariates() twice (as build_tft_dataset() and
    train.py's explicit call both independently do) must be a cheap no-op the
    second time, not a duplicate merge."""
    from branch_b.covariates import attach_calendar_covariates

    frame = _minimal_prepared_frame(["RELIANCE"], "2024-04-05")
    once, _ = attach_calendar_covariates(frame, vix_daily=None, events_dir=None)
    twice, coverage_twice = attach_calendar_covariates(once, vix_daily=None, events_dir=None)

    assert coverage_twice == {"already_attached": True}
    pd.testing.assert_frame_equal(once, twice)


# ---------------------------------------------------------------------------
# Test 9 — market regime feature (prepare_minute_frame)
# ---------------------------------------------------------------------------

def test_prepare_minute_frame_regime_labels_uptrend(tmp_path: Path) -> None:
    """A monotonically rising session should be labeled trending_up once the
    fast/slow SMA gap clears the configured threshold, not range_bound."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    rows = _session_rows("COMP_A", "2024-01-02", n_minutes=60)
    frame = pd.DataFrame(rows)
    # Force a clean, steep uptrend so the fast SMA pulls well above the slow SMA.
    frame = frame.sort_values("date").reset_index(drop=True)
    frame["close"] = 100.0 + frame.index * 1.0
    frame["open"] = frame["close"]
    frame["high"] = frame["close"] + 0.5
    frame["low"] = frame["close"] - 0.5

    result = prepare_minute_frame(frame, config)
    assert "trend_strength" in result.columns
    assert "price_regime" in result.columns
    # Late in the session (once both rolling windows are full of the uptrend),
    # the regime should read trending_up.
    tail = result.sort_values("date").iloc[-5:]
    assert (tail["price_regime"] == "trending_up").all(), tail[["time_idx", "trend_strength", "price_regime"]]


def test_prepare_minute_frame_regime_flat_price_is_range_bound(tmp_path: Path) -> None:
    """A perfectly flat session must never be classified as trending."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    rows = _session_rows("COMP_A", "2024-01-02", n_minutes=60)
    frame = pd.DataFrame(rows)  # _base_row already uses constant OHLC values

    result = prepare_minute_frame(frame, config)
    assert (result["price_regime"] == "range_bound").all()
    assert (result["trend_strength"] == 0.0).all()
