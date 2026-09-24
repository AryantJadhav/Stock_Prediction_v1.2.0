from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def synthetic_corpus(n_stocks: int = 30, n_days: int = 700, seed: int = 0) -> pd.DataFrame:
    """Daily bars for three sectors; one sector loads on a crude factor."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-04-02", periods=n_days)
    market = rng.normal(0, 0.01, n_days)
    crude = rng.normal(0, 0.02, n_days)
    sectors = ["Energy", "Bank", "IT"]
    rows = []
    for i in range(n_stocks):
        sector = sectors[i % 3]
        sector_f = rng.normal(0, 0.01, n_days)
        ret = market + sector_f + rng.normal(0, 0.015, n_days) + (0.3 * crude if sector == "Energy" else 0)
        start = 0 if i < n_stocks - 3 else n_days // 2       # a few late listings
        rows.append(pd.DataFrame({
            "company_id": f"co{i:02d}", "symbol": f"SYM{i:02d}", "date": dates[start:],
            "open": 1.0, "high": 1.0, "low": 1.0,
            "close": 100 * np.exp(np.cumsum(ret))[start:], "volume": 1.0,
            "exchange": "NSE", "sector": sector, "industry": sector,
            "sub_industry": "Unknown", "market_cap": np.nan}))
    return pd.concat(rows, ignore_index=True), dates, crude


def write_macro_csv(path: Path, dates: pd.DatetimeIndex, rets: np.ndarray) -> None:
    close = 60 * np.exp(np.cumsum(rets))
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "Open": close, "High": close,
                  "Low": close, "Close": close, "Volume": 0, "Dividends": 0.0,
                  "Stock Splits": 0.0}).to_csv(path, index=False)


@pytest.fixture
def synthetic_files(tmp_path):
    corpus, dates, crude = synthetic_corpus()
    corpus_path = tmp_path / "corpus.parquet"
    corpus.to_parquet(corpus_path)
    macro_dir = tmp_path / "macro"
    macro_dir.mkdir()
    write_macro_csv(macro_dir / "CRUDE.csv", dates, crude)
    write_macro_csv(macro_dir / "GOLD.csv", dates, np.random.default_rng(9).normal(0, 0.01, len(dates)))
    return corpus_path, macro_dir, dates
