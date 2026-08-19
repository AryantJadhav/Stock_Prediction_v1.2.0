"""The GroupNormalizer must scale each series by ITS OWN price level.

Regression test for a silent, fatal bug: company_id is both a categorical and
the GroupNormalizer group. Encoding it with add_nan=True reserved code 0 for
"unknown" and shifted every real company up by one, while the normalizer indexed
its scale table by the unshifted position -- so each company was normalised by
the PRECEDING company's price level. Training then optimised against a scrambled
target, and nothing raised.

Measured on the 80-stock pilot corpus: corr(scale centre, own price) was -0.01
with the nan slot and 0.99 without it.
"""
import numpy as np
import pandas as pd
import pytest

from branch_b.data import GROUP_ID_CATEGORICALS, make_categorical_encoders
from branch_b.daily import (DAILY_GROUP_IDS, build_daily_dataset,
                            daily_categorical_manifest, make_daily_encoders,
                            prepare_daily_frame)
from branch_b.config import DailyConfig
from tests.conftest import HAS_REAL_PYTORCH_FORECASTING

# A stubbed TimeSeriesDataSet cannot model normalisation, so these only mean
# something against the real library (the Docker image has it).
pytestmark = pytest.mark.skipif(
    not HAS_REAL_PYTORCH_FORECASTING,
    reason="needs real pytorch-forecasting; run inside the branch-b image")


def _corpus(companies: int = 6, days: int = 320, seed: int = 0) -> pd.DataFrame:
    """Companies at deliberately far-apart price levels, so a shifted scale shows."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=days)
    frames = []
    for i in range(companies):
        level = 100.0 * (4 ** i)          # 100, 400, 1600, ... orders of magnitude apart
        close = level * (1 + rng.normal(0, 0.005, days).cumsum())
        close = np.maximum(close, level * 0.5)
        frames.append(pd.DataFrame({
            "date": dates, "company_id": f"c{i}", "symbol": f"c{i}",
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 10_000.0,
            "exchange": "NSE", "sector": "IT", "industry": "Software",
            "sub_industry": "Services", "market_cap": np.nan,
        }))
    return pd.concat(frames, ignore_index=True)


def test_group_id_encoders_have_no_nan_slot():
    """A group id can never be NaN, and the reserved slot breaks the scale lookup."""
    frame = _corpus()
    config = DailyConfig(parquet_path="unused.parquet")
    manifest = daily_categorical_manifest(prepare_daily_frame(frame, config))
    encoders = make_daily_encoders(manifest)

    assert "company_id" in DAILY_GROUP_IDS
    assert "company_id" in GROUP_ID_CATEGORICALS
    # Group id: exactly as many codes as companies, starting at 0.
    company = encoders["company_id"]
    assert len(company.classes_) == frame["company_id"].nunique()
    assert min(company.classes_.values()) == 0
    # A non-group categorical keeps its nan slot, so unseen values stay safe.
    assert 0 in encoders["sector"].classes_.values() or len(encoders["sector"].classes_) > 1
    assert len(encoders["sector"].classes_) == len(set(manifest["sector"])) + 1


def test_each_series_is_normalised_by_its_own_price_level():
    """The bug this file exists for: centre must track the window's own series."""
    frame = _corpus()
    config = DailyConfig(parquet_path="unused.parquet")
    prepared = prepare_daily_frame(frame, config)
    encoders = make_daily_encoders(daily_categorical_manifest(prepared))

    dataset = build_daily_dataset(frame, config, encoders)
    loader = dataset.to_dataloader(train=False, batch_size=128, num_workers=0)

    centres, last_prices = [], []
    for x, _ in loader:
        centres.append(x["target_scale"][:, 0].numpy())
        last_prices.append(x["encoder_target"][:, -1].numpy())
    centre = np.concatenate(centres)
    last = np.concatenate(last_prices)

    assert len(centre) > 0
    correlation = float(np.corrcoef(centre, last)[0, 1])
    assert correlation > 0.95, (
        f"target scale is not aligned with its own series (corr={correlation:.4f}); "
        "a group-id encoder with add_nan=True shifts the GroupNormalizer lookup")
    # And the centre must be the right order of magnitude, not a neighbour's.
    ratio = centre / np.maximum(last, 1e-9)
    assert float(np.median(ratio)) == pytest.approx(1.0, abs=0.5)


def test_minute_group_id_encoder_also_has_no_nan_slot():
    """The minute path shares the defect, so it shares the guarantee."""
    manifest = {
        "company_id": ["a", "b", "c"], "symbol": ["a", "b", "c"],
        "sector": ["IT"], "industry": ["Software"], "sub_industry": ["Services"],
        "exchange": ["NSE"], "market_cap_bucket": ["Unknown"],
        "minute_of_day": ["555"], "day_of_week": ["0"], "is_session_open": ["1"],
        "price_regime": ["range_bound"], "market_regime": ["sideways"],
        "is_rbi_policy_day": ["0"], "is_monthly_expiry_day": ["0"],
    }
    from branch_b import covariates
    for name in covariates.CALENDAR_KNOWN_CATEGORICALS:
        manifest.setdefault(name, ["0"])

    encoders = make_categorical_encoders(manifest)
    assert len(encoders["company_id"].classes_) == 3      # no nan slot
    assert len(encoders["sector"].classes_) == 2          # nan slot kept
