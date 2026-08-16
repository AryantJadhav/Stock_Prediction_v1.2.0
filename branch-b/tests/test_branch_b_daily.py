"""Tests for the daily-bar model (Phase 4).

Focus is on the three places a silent error would hide: the minute->daily
aggregation, the shared trading-day index, and the features that only exist
because this model can see across the overnight boundary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPEN_MIN = 9 * 60 + 15


def _config(tmp_path: Path, **overrides):
    from branch_b.config import DailyConfig
    defaults = dict(parquet_path=tmp_path, max_encoder_length=5, max_prediction_length=2,
                    rolling_volatility_window=3, regime_fast_window=2, regime_slow_window=4,
                    rsi_window=3, macd_fast_window=2, macd_slow_window=4, macd_signal_window=2)
    defaults.update(overrides)
    return DailyConfig(**defaults)


def _minute_session(company: str, date: str, closes: list[float]) -> pd.DataFrame:
    start = pd.Timestamp(date) + pd.Timedelta(minutes=_OPEN_MIN)
    return pd.DataFrame({
        "date": [start + pd.Timedelta(minutes=i) for i in range(len(closes))],
        "open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes],
        "close": closes, "volume": [100.0] * len(closes),
        "company_id": company, "symbol": company.upper(), "exchange": "NSE",
        "sector": "IT", "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
    })


def _daily_history(company: str, n_days: int, start: str = "2024-01-01",
                   sector: str = "IT", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    close = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
    return pd.DataFrame({
        "date": dates, "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": rng.integers(1e5, 1e6, n_days).astype(float),
        "company_id": company, "symbol": company.upper(), "exchange": "NSE",
        "sector": sector, "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
    })


# --- resampling -------------------------------------------------------------

def test_resample_takes_first_open_and_last_close() -> None:
    """The daily open is the session's FIRST minute open and the close its LAST.
    'first'/'last' are positional, so an unsorted input would produce a wrong
    bar rather than an error -- this pins the ordering guarantee."""
    from branch_b.daily import resample_minute_to_daily

    session = _minute_session("aco", "2024-01-02", [100.0, 105.0, 95.0, 102.0])
    shuffled = session.sample(frac=1.0, random_state=1)  # deliberately out of order
    daily = resample_minute_to_daily(shuffled)

    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["open"] == 100.0, "open must be the first minute's open"
    assert row["close"] == 102.0, "close must be the last minute's close"
    assert row["high"] == 106.0 and row["low"] == 94.0
    assert row["volume"] == 400.0, "volume must be the session total"


def test_resample_separates_days_and_companies() -> None:
    from branch_b.daily import resample_minute_to_daily

    frame = pd.concat([
        _minute_session("aco", "2024-01-02", [100.0, 101.0]),
        _minute_session("aco", "2024-01-03", [110.0, 111.0]),
        _minute_session("bco", "2024-01-02", [50.0, 51.0]),
    ], ignore_index=True)
    daily = resample_minute_to_daily(frame)

    assert len(daily) == 3
    assert set(daily["company_id"]) == {"aco", "bco"}
    aco = daily[daily.company_id == "aco"].sort_values("date")
    assert aco["close"].tolist() == [101.0, 111.0]
    # Static per-company fields must survive the aggregation.
    assert set(daily["sector"]) == {"IT"}


# --- trading-day index ------------------------------------------------------

def test_trading_day_index_is_shared_across_companies() -> None:
    """Company A's day 3 and company B's day 3 must be the SAME calendar date.
    A per-company row counter would satisfy neither the cross-sectional joins
    nor a company that missed a day."""
    from branch_b.daily import assign_trading_day_index

    dates = pd.Series(pd.to_datetime([
        "2024-01-02", "2024-01-03", "2024-01-04",   # company A, complete
        "2024-01-02", "2024-01-04",                  # company B, missed the 3rd
    ]))
    index = assign_trading_day_index(dates)
    assert index.tolist() == [0, 1, 2, 0, 2], "B's 04 Jan must be 2, not 1"


def test_trading_day_index_ignores_non_trading_days() -> None:
    """A market holiday is simply a date nobody traded -- it must not become a
    gap in the index, so consecutive trading days stay consecutive."""
    from branch_b.daily import assign_trading_day_index

    # Fri 5 Jan -> Mon 8 Jan 2024: a weekend, not missing data.
    dates = pd.Series(pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"]))
    assert assign_trading_day_index(dates).tolist() == [0, 1, 2]


# --- features unique to daily ----------------------------------------------

def test_gap_return_measures_the_overnight_move(tmp_path: Path) -> None:
    """The whole reason this model exists: the minute model's encoder may never
    span this boundary, so it cannot represent this quantity at all."""
    from branch_b.daily import prepare_daily_frame

    frame = _daily_history("aco", 12)
    frame.loc[:, "close"] = 100.0
    frame.loc[:, "open"] = 100.0
    frame.loc[5, "open"] = 110.0   # day 5 gaps up 10% from day 4's close
    result = prepare_daily_frame(frame, _config(tmp_path)).sort_values("date").reset_index(drop=True)

    np.testing.assert_allclose(result.loc[5, "gap_return"], 0.10, atol=1e-12)
    assert result.loc[4, "gap_return"] == 0.0
    # First bar has no prior close, so the gap is undefined -> neutral 0.
    assert result.loc[0, "gap_return"] == 0.0


def test_true_range_includes_the_gap(tmp_path: Path) -> None:
    """A plain high-low spread would miss a gap entirely; true range must not."""
    from branch_b.daily import prepare_daily_frame

    frame = _daily_history("aco", 12)
    for column in ("open", "high", "low", "close"):
        frame.loc[:, column] = 100.0
    # Day 6 trades in a tight band but far above yesterday's close.
    frame.loc[6, ["open", "high", "low", "close"]] = [120.0, 121.0, 119.0, 120.0]
    result = prepare_daily_frame(frame, _config(tmp_path)).sort_values("date").reset_index(drop=True)

    high_low_only = (121.0 - 119.0) / 100.0
    assert result.loc[6, "true_range"] > high_low_only, "true range ignored the gap"
    np.testing.assert_allclose(result.loc[6, "true_range"], (121.0 - 100.0) / 100.0, atol=1e-12)


def test_indicators_do_not_reset_between_days(tmp_path: Path) -> None:
    """The minute model resets every indicator at each session open by design.
    The daily model must NOT -- continuity across days is its entire purpose."""
    from branch_b.daily import prepare_daily_frame

    frame = _daily_history("aco", 40)
    frame["close"] = 100.0 + np.arange(len(frame), dtype=float)  # steady uptrend
    # Regime windows near the production 20/60 rather than the tiny defaults
    # this module's helper uses: with fast=2/slow=4 the two SMAs on a +1/day
    # ramp sit only ~0.7% apart, below the 2% threshold, so "range_bound" would
    # be the CORRECT answer and the test would be asserting the wrong thing.
    config = _config(tmp_path, regime_fast_window=5, regime_slow_window=20)
    result = prepare_daily_frame(frame, config).sort_values("date")

    # A sustained rise must accumulate, not restart at neutral every row.
    assert result["rsi"].iloc[-1] > 90.0
    assert (result["trend_strength"].iloc[-5:] > 0).all()
    assert (result["price_regime"].iloc[-5:] == "trending_up").all()


def test_daily_features_have_no_lookahead(tmp_path: Path) -> None:
    from branch_b.daily import prepare_daily_frame

    config = _config(tmp_path)
    frame = _daily_history("aco", 40, seed=5)
    full = prepare_daily_frame(frame, config).sort_values("date")
    partial = prepare_daily_frame(frame.iloc[:25].copy(), config).sort_values("date")
    for column in ("rsi", "macd", "gap_return", "true_range", "trend_strength", "rolling_volatility"):
        np.testing.assert_allclose(full[column].to_numpy()[:25], partial[column].to_numpy(),
                                   atol=1e-9, err_msg=f"{column} changed when future days were removed")


def test_duplicate_daily_bar_is_rejected(tmp_path: Path) -> None:
    """Two rows for one company-day means the resample went wrong upstream;
    silently keeping both would corrupt every window that spans it."""
    from branch_b.data import DataValidationError
    from branch_b.daily import prepare_daily_frame

    frame = pd.concat([_daily_history("aco", 12), _daily_history("aco", 12)], ignore_index=True)
    with pytest.raises(DataValidationError, match="Duplicate daily bar"):
        prepare_daily_frame(frame, _config(tmp_path))


def test_cross_sectional_uses_the_shared_day_index(tmp_path: Path) -> None:
    from branch_b.daily import prepare_daily_frame

    frames = [_daily_history(f"co{i:02d}", 30, sector=["Fin", "IT", "Energy"][i % 3], seed=i)
              for i in range(30)]
    result = prepare_daily_frame(pd.concat(frames, ignore_index=True), _config(tmp_path))

    expected = result.groupby("time_idx")["close_return"].mean()
    np.testing.assert_allclose(result.groupby("time_idx")["market_proxy_return"].first(), expected)
    np.testing.assert_allclose(result["relative_return"],
                               result["close_return"] - result["market_proxy_return"])
    assert result.groupby("time_idx")["market_proxy_return"].nunique().eq(1).all()


def test_thin_universe_neutralises_daily_cross_section(tmp_path: Path) -> None:
    from branch_b.daily import prepare_daily_frame

    frames = [_daily_history(f"co{i:02d}", 20, seed=i) for i in range(3)]
    with pytest.warns(UserWarning, match="fewer than"):
        result = prepare_daily_frame(pd.concat(frames, ignore_index=True), _config(tmp_path))
    assert (result["market_proxy_return"] == 0.0).all()
    assert (result["sector_return"] == 0.0).all()


def test_filter_sufficient_history_drops_short_companies(tmp_path: Path) -> None:
    from branch_b.daily import filter_sufficient_history, prepare_daily_frame

    config = _config(tmp_path)  # needs 5 + 2 = 7 bars
    frame = pd.concat([_daily_history("longco", 20), _daily_history("shortco", 4)],
                      ignore_index=True)
    prepared = prepare_daily_frame(frame, config)
    kept = filter_sufficient_history(prepared, config)
    assert set(kept["company_id"]) == {"longco"}


def test_filter_sufficient_history_raises_when_nothing_qualifies(tmp_path: Path) -> None:
    from branch_b.data import DataValidationError
    from branch_b.daily import filter_sufficient_history, prepare_daily_frame

    config = _config(tmp_path)
    prepared = prepare_daily_frame(_daily_history("shortco", 4), config)
    with pytest.raises(DataValidationError, match="No company has"):
        filter_sufficient_history(prepared, config)


# --- wiring -----------------------------------------------------------------

def test_daily_feature_lists_match_what_is_computed(tmp_path: Path) -> None:
    """A feature computed but not registered is invisible to the model; a
    feature registered but not computed is a KeyError at dataset build."""
    from branch_b import daily as daily_module
    from branch_b.daily import prepare_daily_frame

    frames = [_daily_history(f"co{i:02d}", 30, seed=i) for i in range(25)]
    result = prepare_daily_frame(pd.concat(frames, ignore_index=True), _config(tmp_path))

    declared = (daily_module.DAILY_OBSERVED_REALS
                + [c for c in daily_module.DAILY_KNOWN_REALS if c != "time_idx"]
                + daily_module.DAILY_STATIC_CATEGORICALS
                + daily_module.DAILY_KNOWN_CATEGORICALS
                + daily_module.DAILY_UNKNOWN_CATEGORICALS)
    missing = [name for name in declared if name not in result.columns]
    assert not missing, f"declared but never computed: {missing}"
    for unique_to_daily in ("gap_return", "true_range"):
        assert unique_to_daily in daily_module.DAILY_OBSERVED_REALS


def test_daily_manifest_covers_every_categorical(tmp_path: Path) -> None:
    from branch_b import daily as daily_module
    from branch_b.daily import daily_categorical_manifest, prepare_daily_frame

    frames = [_daily_history(f"co{i:02d}", 30, sector=["Fin", "IT"][i % 2], seed=i)
              for i in range(25)]
    result = prepare_daily_frame(pd.concat(frames, ignore_index=True), _config(tmp_path))
    manifest = daily_categorical_manifest(result)

    for feature in (daily_module.DAILY_STATIC_CATEGORICALS
                    + daily_module.DAILY_KNOWN_CATEGORICALS
                    + daily_module.DAILY_UNKNOWN_CATEGORICALS):
        assert feature in manifest, f"{feature} missing from the manifest"
        assert manifest[feature], f"{feature} has an empty vocabulary"
    # Values actually present must be covered, or encoding maps them to NaN.
    assert set(result["sector"].unique()) <= set(manifest["sector"])


def test_daily_model_is_not_session_bounded() -> None:
    """Guard the defining property: grouping on company_id alone. If a session
    key ever reappears in group_ids, this model silently becomes the minute
    model and its whole reason for existing is gone."""
    source = (Path(__file__).parent.parent / "branch_b" / "daily.py").read_text(encoding="utf-8")
    assert 'group_ids=["company_id"]' in source
    assert "series_id" not in source.split("def build_daily_dataset")[1]
