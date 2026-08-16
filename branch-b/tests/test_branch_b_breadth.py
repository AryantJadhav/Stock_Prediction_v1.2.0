"""Breadth features: can the model tell "no market data" from "market flat"?

Stocks legitimately end on different dates, so the number of constituents in the
cross-section changes over the corpus. Without breadth, a neutralised 0.0 proxy
looks exactly like a genuinely flat market.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from branch_b.config import DataConfig
from branch_b.data import OBSERVED_REALS, prepare_minute_frame


def _session(company: str, day: str, minutes: int, sector: str = "IT", start: float = 100.0):
    stamps = pd.date_range(f"{day} 09:15:00", periods=minutes, freq="min")
    return pd.DataFrame({
        "date": stamps,
        "open": start, "high": start + 1.0, "low": start - 1.0, "close": start,
        "volume": 1_000.0,
        "company_id": company, "symbol": company, "exchange": "NSE",
        "sector": sector, "industry": "Software", "sub_industry": "Services",
        "market_cap": np.nan,
    })


def _config(tmp_path, floor=3):
    # DataConfig is frozen, so the floor goes in through the constructor.
    return DataConfig(parquet_path=tmp_path / "unused.parquet",
                      min_companies_for_cross_section=floor)


def test_breadth_features_are_declared_as_model_inputs():
    assert "cross_section_breadth" in OBSERVED_REALS
    assert "sector_breadth" in OBSERVED_REALS


def test_breadth_counts_only_companies_present_at_that_timestamp(tmp_path):
    """A company that has stopped trading must not inflate later breadth."""
    minutes = 30
    frames = [_session(f"c{i}", "2024-01-02", minutes) for i in range(4)]
    # c3 stops halfway through the session -- exactly the uneven-end-date case.
    frames[3] = frames[3].iloc[: minutes // 2].copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = prepare_minute_frame(pd.concat(frames, ignore_index=True), _config(tmp_path))

    breadth = result.groupby("date")["cross_section_breadth"].first()
    assert breadth.iloc[0] == 4.0
    assert breadth.iloc[-1] == 3.0
    # No row may be dated after its own company's last bar.
    last = result.groupby("company_id")["date"].max()
    assert (result["date"] <= result["company_id"].map(last)).all()


def test_thin_timestamps_are_distinguishable_from_a_flat_market(tmp_path):
    """The whole point: proxy 0.0 + low breadth != proxy 0.0 + full breadth."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        thin = prepare_minute_frame(
            pd.concat([_session("c0", "2024-01-02", 20)], ignore_index=True),
            _config(tmp_path, floor=3))
        # Four identical companies: a genuinely flat market, above the floor.
        flat = prepare_minute_frame(
            pd.concat([_session(f"c{i}", "2024-01-02", 20) for i in range(4)],
                      ignore_index=True),
            _config(tmp_path, floor=3))

    assert (thin["market_proxy_return"] == 0.0).all()
    assert (flat["market_proxy_return"] == 0.0).all()
    # Identical proxy, different breadth -- so the pair is not ambiguous.
    assert (thin["cross_section_breadth"] == 1.0).all()
    assert (flat["cross_section_breadth"] == 4.0).all()


def test_breadth_is_not_neutralised_on_thin_timestamps(tmp_path):
    """Breadth must stay a true count; neutralising it would defeat its purpose."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = prepare_minute_frame(
            pd.concat([_session(f"c{i}", "2024-01-02", 15) for i in range(2)],
                      ignore_index=True),
            _config(tmp_path, floor=5))

    assert (result["market_proxy_return"] == 0.0).all()   # neutralised
    assert (result["cross_section_breadth"] == 2.0).all()  # but breadth is real
    assert (result["cross_section_breadth"] > 0).all()


def test_sector_breadth_counts_within_the_sector(tmp_path):
    frames = [_session("a0", "2024-01-02", 12, sector="IT"),
              _session("a1", "2024-01-02", 12, sector="IT"),
              _session("b0", "2024-01-02", 12, sector="Pharma")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = prepare_minute_frame(pd.concat(frames, ignore_index=True),
                                      _config(tmp_path, floor=2))

    by_sector = result.groupby("sector")["sector_breadth"].first()
    assert by_sector["IT"] == 2.0
    assert by_sector["Pharma"] == 1.0
    # Sector breadth can never exceed the whole cross-section.
    assert (result["sector_breadth"] <= result["cross_section_breadth"]).all()
