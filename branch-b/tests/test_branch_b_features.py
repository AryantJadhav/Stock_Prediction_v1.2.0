"""Tests for the Phase 2 feature set: technical indicators, cross-sectional
context, the monthly F&O expiry calendar, and the quantile configuration.

Kept in its own module rather than appended to test_branch_b.py so the original
suite stays readable; tests/conftest.py stubs torch/pytorch_forecasting for both.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_OPEN_MIN = 9 * 60 + 15  # NSE session open, 09:15


def _make_config(tmp_path: Path):
    from branch_b.config import DataConfig
    return DataConfig(parquet_path=tmp_path, max_encoder_length=10, max_prediction_length=4)


def _session(company: str, date: str, n_minutes: int, sector: str = "IT") -> pd.DataFrame:
    """One gap-free (company, date) session of valid OHLCV bars."""
    start = pd.Timestamp(date) + pd.Timedelta(minutes=_OPEN_MIN)
    stamps = [start + pd.Timedelta(minutes=i) for i in range(n_minutes)]
    return pd.DataFrame({
        "date": stamps, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 1000.0, "company_id": company, "symbol": company, "exchange": "NSE",
        "sector": sector, "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
    })


# --- monthly F&O expiry calendar -------------------------------------------

def test_monthly_expiry_is_last_thursday_and_rolls_over() -> None:
    """Must land on the LAST Thursday, read 0 on expiry day, and roll to next
    month's contract the day after -- never a negative or stale distance."""
    from branch_b.calendars import days_to_monthly_expiry, is_monthly_expiry_day

    dates = pd.Series(pd.to_datetime(["2026-08-03", "2026-08-27", "2026-08-28", "2026-09-24"]))
    # Guard the fixture itself, so editing the dates fails loudly instead of
    # quietly weakening the assertion below.
    for iso in ("2026-08-27", "2026-09-24"):
        stamp = pd.Timestamp(iso)
        assert stamp.day_name() == "Thursday"
        assert (stamp + pd.Timedelta(days=7)).month != stamp.month

    assert days_to_monthly_expiry(dates).tolist() == [24.0, 0.0, 27.0, 0.0]
    assert is_monthly_expiry_day(dates).tolist() == ["0", "1", "0", "1"]


def test_monthly_expiry_preserves_index_and_caps() -> None:
    """Same contract as the RBI calendar: the result is assigned straight onto
    a frame, so it must keep the caller's index."""
    from branch_b.calendars import days_to_monthly_expiry

    dates = pd.Series(pd.to_datetime(["2026-08-03", "2026-08-04"]), index=[77, 42])
    result = days_to_monthly_expiry(dates, horizon_cap=5)
    assert result.index.tolist() == [77, 42]
    assert (result <= 5).all()


# --- technical indicators ---------------------------------------------------

def test_rsi_bounded_flat_is_neutral_unbroken_gains_peg_high(tmp_path: Path) -> None:
    """Both branches divide by a zero average loss. This pins the distinction:
    a FLAT session has no directional strength (50), an unbroken run of gains
    is genuinely overbought (100)."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    flat = prepare_minute_frame(_session("COMP_A", "2024-01-02", 60), config)
    assert flat["rsi"].between(0, 100).all()
    assert (flat["rsi"] == 50.0).all(), "flat prices must not read as overbought"

    rising = _session("COMP_A", "2024-01-02", 60)
    rising["close"] = 100.0 + np.arange(len(rising), dtype=float)
    rising["open"] = rising["high"] = rising["low"] = rising["close"]
    climbing = prepare_minute_frame(rising, config)
    assert climbing["rsi"].iloc[-1] == 100.0


def test_indicators_are_price_scale_invariant(tmp_path: Path) -> None:
    """This corpus spans roughly Rs.10 to Rs.100000 stocks and the reals share
    one globally-fitted scaler, so indicators are ratios. Scaling one company's
    prices 1000x must leave them bit-identical; a raw MACD line would not."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    frame = _session("COMP_A", "2024-01-02", 60)
    frame["close"] = 100.0 + np.sin(np.arange(len(frame)) / 4.0)
    frame["open"] = frame["close"]
    frame["high"] = frame["close"] + 0.5
    frame["low"] = frame["close"] - 0.5

    result = prepare_minute_frame(frame, config)
    np.testing.assert_allclose(result["macd_histogram"], result["macd"] - result["macd_signal"])

    scaled = frame.copy()
    for column in ("open", "high", "low", "close"):
        scaled[column] *= 1000.0
    rescaled = prepare_minute_frame(scaled, config)
    for column in ("rsi", "macd", "macd_signal", "macd_histogram", "vwap_distance"):
        np.testing.assert_allclose(result[column], rescaled[column], atol=1e-9,
                                   err_msg=f"{column} is price-scale dependent")


def test_indicators_have_no_lookahead(tmp_path: Path) -> None:
    """Truncating future bars must not change an already-computed value.
    A centred/non-causal window would fail this."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    frame = _session("COMP_A", "2024-01-02", 60)
    frame["close"] = 100.0 + np.cos(np.arange(len(frame)) / 3.0)

    full = prepare_minute_frame(frame, config)
    partial = prepare_minute_frame(frame.iloc[:30].copy(), config)
    for column in ("rsi", "macd", "vwap_distance", "trend_strength", "rolling_volatility"):
        np.testing.assert_allclose(full[column].iloc[:30], partial[column], atol=1e-9,
                                   err_msg=f"{column} changed when future rows were removed")


def test_indicators_reset_at_every_session_open(tmp_path: Path) -> None:
    """series_id is (company, trading date), so each session warms up from
    scratch -- an indicator must never carry state across the overnight gap."""
    from branch_b.data import prepare_minute_frame

    config = _make_config(tmp_path)
    day_one = _session("COMP_A", "2024-01-02", 40)
    day_one["close"] = 100.0 + np.arange(len(day_one), dtype=float)
    # high/low must follow the close, or the bar is internally impossible --
    # a close of 139 inside a 99..101 envelope. Harmless before the OHLC
    # envelope guard existed; now correctly rejected as corruption.
    day_one["open"] = day_one["close"]
    day_one["high"] = day_one["close"] + 0.5
    day_one["low"] = day_one["close"] - 0.5
    day_two = _session("COMP_A", "2024-01-03", 40)
    result = prepare_minute_frame(pd.concat([day_one, day_two], ignore_index=True), config)

    first_rows = result.sort_values("date").groupby("series_id").first()
    assert (first_rows["rsi"] == 50.0).all()
    assert (first_rows["macd"] == 0.0).all()

    # VWAP is NOT neutral on the opening bar -- with one bar accumulated, VWAP
    # is exactly that bar's typical price, so the distance is a real value.
    # What must hold is that day two starts from that single bar alone and
    # carries none of day one's turnover.
    opening = day_two.iloc[0]
    typical = (opening["high"] + opening["low"] + opening["close"]) / 3.0
    np.testing.assert_allclose(first_rows.loc["COMP_A::2024-01-03", "vwap_distance"],
                               opening["close"] / typical - 1.0, atol=1e-12)


# --- cross-sectional context ------------------------------------------------

def _wide_universe(n_companies: int, n_minutes: int) -> pd.DataFrame:
    sectors = ["Financials", "IT", "Energy"]
    rng = np.random.default_rng(7)
    frames = []
    for index in range(n_companies):
        rows = _session(f"CO{index:02d}", "2024-01-02", n_minutes, sectors[index % len(sectors)])
        rows["close"] = 100.0 * np.cumprod(1 + rng.normal(0, 0.001, len(rows)))
        rows["open"] = rows["close"]
        rows["high"] = rows["close"] * 1.001
        rows["low"] = rows["close"] * 0.999
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def test_cross_sectional_returns_match_independent_means(tmp_path: Path) -> None:
    from branch_b.data import prepare_minute_frame

    result = prepare_minute_frame(_wide_universe(30, 40), _make_config(tmp_path))

    expected_market = result.groupby("date")["close_return"].mean()
    np.testing.assert_allclose(result.groupby("date")["market_proxy_return"].first(), expected_market)
    expected_sector = result.groupby(["sector", "date"])["close_return"].mean()
    np.testing.assert_allclose(result.groupby(["sector", "date"])["sector_return"].first(), expected_sector)
    np.testing.assert_allclose(result["relative_return"],
                               result["close_return"] - result["market_proxy_return"])
    # Every company in a given minute sees the same market.
    assert result.groupby("date")["market_proxy_return"].nunique().eq(1).all()
    # After the opening bar (where every close_return is 0) sectors must diverge.
    after_open = result[result["time_idx"] > 0]
    assert after_open.groupby("date")["sector_return"].nunique().eq(3).all()


def test_thin_universe_neutralises_cross_section_with_warning(tmp_path: Path) -> None:
    """Averaging three stocks into a "market return" would be a quietly wrong
    feature, and would silently differ from what training computed. Below the
    floor these go neutral AND say so."""
    from branch_b.data import prepare_minute_frame

    with pytest.warns(UserWarning, match="fewer than"):
        result = prepare_minute_frame(_wide_universe(3, 40), _make_config(tmp_path))
    assert (result["market_proxy_return"] == 0.0).all()
    assert (result["sector_return"] == 0.0).all()


# --- quantile configuration -------------------------------------------------

def test_quantiles_sorted_and_carry_interval_bounds() -> None:
    """evaluate.py and the feature export locate the median and the 80%
    interval by position, so the tuple must stay sorted and contain them."""
    from branch_b.config import ModelConfig

    quantiles = ModelConfig().quantiles
    assert list(quantiles) == sorted(quantiles)
    for required in (0.1, 0.5, 0.9):
        assert required in quantiles
    assert quantiles.index(0.5) == 2, "median must be the middle of the five"


def test_evaluate_does_not_hardcode_quantile_positions() -> None:
    """Regression guard: the median used to be pred[..., 1], which silently
    pointed at the 0.25 quantile once the tuple grew to five entries."""
    source = (Path(__file__).parent.parent / "branch_b" / "evaluate.py").read_text(encoding="utf-8")
    assert "pred[..., 1]" not in source
    assert "median_index" in source


def test_new_features_are_registered_for_the_model() -> None:
    """A feature computed but never listed is invisible to the TFT, and a
    categorical listed but absent from the vocab scan is a KeyError at
    encoder-fitting time. Both directions are checked here."""
    from branch_b import data as data_module

    for feature in ("rsi", "macd", "macd_signal", "macd_histogram", "vwap_distance",
                    "market_proxy_return", "sector_return", "relative_return"):
        assert feature in data_module.OBSERVED_REALS, f"{feature} not registered"
    assert "days_to_monthly_expiry" in data_module.KNOWN_REALS
    assert "is_monthly_expiry_day" in data_module.KNOWN_CATEGORICALS


# --- symbol filtering (regression guard) ------------------------------------

def _write_corpus(tmp_path: Path) -> Path:
    """Two per-stock files whose company_id (table name) differs from their
    symbol (NSE ticker) -- the exact shape Phase 1's metadata join produces."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = tmp_path / "parquet_stocks"
    directory.mkdir()
    for company, ticker in (("mm", "M_M"), ("reliance", "RELIANCE")):
        stamps = pd.date_range("2024-01-02 09:15", periods=30, freq="min")
        frame = pd.DataFrame({
            "date": stamps, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
            "volume": 1000.0, "company_id": company, "symbol": ticker, "exchange": "NSE",
            "sector": "IT", "industry": "Software", "sub_industry": "SaaS", "market_cap": 5e9,
        })
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False),
                       directory / f"{company}.parquet")
    return directory


def test_symbol_filter_accepts_table_names(tmp_path: Path) -> None:
    """REGRESSION: the exporter used to write the table name into both
    company_id and symbol. Once `symbol` became the real NSE ticker, filtering
    on symbol alone matched NOTHING for every caller passing table names --
    which is what the entire CLI does. A run would then "succeed" on a fraction
    of the requested data instead of failing."""
    from branch_b.data import ParquetMinuteReader

    reader = ParquetMinuteReader(_write_corpus(tmp_path))
    by_table = reader.read_period("2024-01-01", "2024-01-03", 100_000, symbols=["mm"])
    assert len(by_table) == 30, "table name matched nothing"
    assert set(by_table["company_id"]) == {"mm"}

    # Real tickers must keep working too.
    by_ticker = reader.read_period("2024-01-01", "2024-01-03", 100_000, symbols=["RELIANCE"])
    assert len(by_ticker) == 30
    assert set(by_ticker["company_id"]) == {"reliance"}


def test_unknown_symbol_raises_instead_of_shrinking_silently(tmp_path: Path) -> None:
    """A typo must not quietly reduce the dataset -- that is how a training run
    reports success while having seen almost none of the requested data."""
    from branch_b.data import DataValidationError, ParquetMinuteReader

    reader = ParquetMinuteReader(_write_corpus(tmp_path))
    for call in (
        lambda: reader.read_period("2024-01-01", "2024-01-03", 100_000, symbols=["mm", "nosuchco"]),
        lambda: reader.validate("2024-06-01", symbols=["nosuchco"]),
        lambda: reader.categorical_manifest(symbols=["nosuchco"]),
    ):
        with pytest.raises(DataValidationError, match="match no Parquet file"):
            call()
