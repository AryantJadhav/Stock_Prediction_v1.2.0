"""Load the verified daily stock corpus and the macro series onto one calendar.

THE MACRO TIMING RULE. The macro CSVs are US-session bars (WTI crude and gold
futures in USD, USDINR), and a bar dated D closes after the Indian close on D.
So on Indian date t the only macro value a trader actually has is the last
close dated STRICTLY BEFORE t. Using the same-date bar would hand the model
several hours of the future. `lag_to_calendar` enforces this, and a value older
than `max_staleness_days` is treated as missing rather than carried forward.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from branch_d.config import DataConfig
from branch_d.data.quality import QualityReport, repair

STOCK_COLUMNS = ["company_id", "symbol", "date", "close", "sector", "industry", "sub_industry"]
META_COLUMNS = ("sector", "industry", "sub_industry")


@dataclass(frozen=True)
class LoadedData:
    frame: pd.DataFrame              # long: one row per (node, date), macro rows included
    calendar: pd.DatetimeIndex       # Indian trading dates in the window
    macro_ids: tuple[str, ...]
    universe: pd.DataFrame           # one row per stock: company_id, symbol, industry, sector
    macro_coverage: dict[str, float]  # share of calendar dates with a macro value
    quality: QualityReport


def load_stocks(path: Path, start: str, end: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=STOCK_COLUMNS)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))].copy()
    df["company_id"] = df["company_id"].astype(str)
    for col in META_COLUMNS:
        df[col] = df[col].fillna("Unknown").astype(str)
    if df.duplicated(["company_id", "date"]).any():
        raise ValueError("stock corpus has duplicate (company_id, date) rows")
    if df["close"].isna().any() or (df["close"] <= 0).any():
        raise ValueError("stock corpus has missing or non-positive closes")
    return df.sort_values(["company_id", "date"]).reset_index(drop=True)


def read_macro_csv(path: Path) -> pd.Series:
    raw = pd.read_csv(path, usecols=["date", "Close"])
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw.dropna().drop_duplicates("date", keep="last").sort_values("date")
    raw = raw[raw["Close"] > 0]
    return raw.set_index("date")["Close"].astype("float64")


def lag_to_calendar(series: pd.Series, calendar: pd.DatetimeIndex,
                    max_staleness_days: int) -> pd.Series:
    """For each calendar date, the last value dated strictly before it."""
    left = pd.DataFrame({"date": calendar})
    right = pd.DataFrame({"macro_date": series.index, "value": series.to_numpy()})
    merged = pd.merge_asof(left, right, left_on="date", right_on="macro_date",
                           direction="backward", allow_exact_matches=False,
                           tolerance=pd.Timedelta(days=max_staleness_days))
    return pd.Series(merged["value"].to_numpy(), index=calendar, name=series.name)


def load_data(cfg: DataConfig) -> LoadedData:
    stocks, calendar, quality = repair(load_stocks(cfg.stock_corpus, cfg.start, cfg.end),
                                       cfg.min_coverage, cfg.max_phantom_bars)
    parts = [stocks]
    coverage: dict[str, float] = {}
    for node_id, file_name in cfg.macro_files.items():
        lagged = lag_to_calendar(read_macro_csv(cfg.macro_dir / file_name), calendar,
                                 cfg.macro_max_staleness_days)
        coverage[node_id] = float(lagged.notna().mean())
        macro = pd.DataFrame({"company_id": node_id, "symbol": node_id, "date": calendar,
                              "close": lagged.to_numpy()})
        for col in META_COLUMNS:
            macro[col] = "Unknown"
        parts.append(macro.dropna(subset=["close"]))
    universe = stocks.drop_duplicates("company_id")[["company_id", "symbol", "sector", "industry"]]
    return LoadedData(frame=pd.concat(parts, ignore_index=True), calendar=calendar,
                      macro_ids=tuple(cfg.macro_files), universe=universe.reset_index(drop=True),
                      macro_coverage=coverage, quality=quality)
