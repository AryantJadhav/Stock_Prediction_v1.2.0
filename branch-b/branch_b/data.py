"""Memory-bounded Parquet loading and TFT feature construction.

Target is minute close price.  ``series_id`` includes company and trading date,
so no encoder/decoder window can bridge an overnight or weekend session gap.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, NaNLabelEncoder
from tqdm.auto import tqdm

from . import covariates
from .config import DataConfig
from .covariates import attach_calendar_covariates, load_vix_daily

TARGET = "close"
STATIC_CATEGORICALS = ["company_id", "symbol", "sector", "industry", "sub_industry", "exchange", "market_cap_bucket"]
# is_rbi_policy_day is known ahead of time (RBI's calendar is public); price_regime is not
# (it's derived from price history up to "now"), so it lives in UNKNOWN_CATEGORICALS instead.
KNOWN_CATEGORICALS = ["minute_of_day", "day_of_week", "is_session_open", *covariates.CALENDAR_KNOWN_CATEGORICALS]
UNKNOWN_CATEGORICALS = ["price_regime"]
KNOWN_REALS = ["time_idx", "minutes_since_open", "minutes_to_close", *covariates.CALENDAR_KNOWN_REALS]
OBSERVED_REALS = ["open", "high", "low", "close", "volume", "close_return", "rolling_volatility", "trend_strength"]
RAW_COLUMNS = ["date", "open", "high", "low", "close", "volume", "company_id", "symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"]

# TFT stores every static categorical's distinct values as embedding_labels, which end up
# flattened into Lightning/MLflow hyperparameter keys. MLflow only allows alphanumerics,
# "_", "-", ".", " ", ":", "/" in a param name, so raw values like the NSE symbol "M&M" or a
# sector name with "&"/"," must be scrubbed before they ever reach the categorical vocabulary.
_MLFLOW_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_\-. :/]")


def _mlflow_safe_category(value: pd.Series) -> pd.Series:
    cleaned = value.fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    return cleaned.str.replace(_MLFLOW_UNSAFE_CHARS, "_", regex=True)


class DataValidationError(ValueError):
    pass


class MemoryGuardError(RuntimeError):
    pass


def _timestamp(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    result = pd.Timestamp(value)
    return result.tz_convert(None) if result.tzinfo else result


class ParquetMinuteReader:
    """Arrow Dataset scanner: only batches and selected columns enter memory."""

    def __init__(self, parquet_path: str | Path, batch_size: int = 131_072) -> None:
        self.path = Path(parquet_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        sources = sorted(self.path.glob("*.parquet")) if self.path.is_dir() else self.path
        if isinstance(sources, list) and not sources:
            raise DataValidationError(f"No Parquet files found in {self.path}")
        self.dataset = ds.dataset(sources, format="parquet")
        missing = set(RAW_COLUMNS) - set(self.dataset.schema.names)
        if missing:
            raise DataValidationError(f"Missing canonical parquet columns: {sorted(missing)}")
        self.batch_size = batch_size

    def _filter(self, start: str | None = None, end: str | None = None, symbols: list[str] | None = None):
        """Shared predicate builder so validate()/categorical_manifest()/read_period()
        and their count_rows() progress totals all see the exact same filter --
        a mismatch there would make a progress bar's total wrong, not just slow."""
        predicate = None
        if start:
            predicate = ds.field("date") >= pa.scalar(_timestamp(start).to_datetime64())
        if end:
            right = ds.field("date") < pa.scalar(_timestamp(end).to_datetime64())
            predicate = right if predicate is None else predicate & right
        if symbols:
            right = ds.field("symbol").isin(list(symbols))
            predicate = right if predicate is None else predicate & right
        return predicate

    def _scanner(self, columns: list[str], start: str | None = None, end: str | None = None, *,
                 symbols: list[str] | None = None, use_threads: bool = True):
        predicate = self._filter(start, end, symbols)
        return self.dataset.scanner(columns=columns, filter=predicate, batch_size=self.batch_size, use_threads=use_threads)

    def validate(self, as_of: str | date | datetime, symbols: list[str] | None = None) -> dict[str, Any]:
        """Fail loudly on future dates and invalid bars; reports static null rate by company.

        symbols=None (default) validates the whole dataset, as before. Passing a
        symbol subset restricts the scan to just those -- useful when you're only
        about to train on a handful of stocks and don't want to pay the cost of
        validating all 500+ every run."""
        # A date-only --as-of is a trading-day cutoff, rather than midnight at
        # the beginning of that day. Preserve timestamp precision when one is
        # explicitly supplied.
        cutoff = _timestamp(as_of)
        if isinstance(as_of, str) and len(as_of) == 10:
            cutoff = cutoff + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        totals: Counter[str] = Counter()
        missing: dict[str, Counter[str]] = {name: Counter() for name in ("sector", "industry", "sub_industry", "market_cap")}
        rows = 0
        latest: pd.Timestamp | None = None
        earliest: pd.Timestamp | None = None
        columns = ["date", "company_id", "symbol", "open", "high", "low", "close", "volume", "sector", "industry", "sub_industry", "market_cap"]
        # Canonical data must be sorted by company and timestamp. Keeping only
        # the last timestamp per company makes the full preflight bounded by
        # company count, while checking continuity across Arrow batches.
        last_timestamp_by_company: dict[str, pd.Timestamp] = {}
        # First-seen timestamp per company -- since the scan is forced single-threaded
        # and strictly company/date ordered (see note below), the first time a company
        # is encountered is genuinely its earliest row, not just the earliest-in-batch.
        first_timestamp_by_company: dict[str, pd.Timestamp] = {}
        # Validation checks depend on batches arriving in strict company_id/date order.
        # Arrow's threaded scanner does not guarantee ordering across fragments, so we
        # force single-threaded mode here only; read_period and categorical_manifest
        # keep use_threads=True for performance.
        # count_rows() reads Parquet row-group metadata only (no column decode), so this
        # stays cheap even on huge datasets and gives the progress bar below a real total.
        total_rows = self.dataset.count_rows(filter=self._filter(symbols=symbols))
        progress = tqdm(total=total_rows, desc="Validating parquet data", unit="rows", unit_scale=True)
        try:
            for batch in self._scanner(columns, symbols=symbols, use_threads=False).to_batches():
                frame = batch.to_pandas()
                rows += len(frame)
                progress.update(len(frame))
                dates = pd.to_datetime(frame.date, errors="coerce")
                if dates.isna().any():
                    raise DataValidationError("Found null/unparsable date values")
                batch_latest = dates.max()
                latest = batch_latest if latest is None else max(latest, batch_latest)
                batch_earliest = dates.min()
                earliest = batch_earliest if earliest is None else min(earliest, batch_earliest)
                if batch_latest > cutoff:
                    sample = frame.loc[dates > cutoff, ["company_id", "symbol", "date"]].head(10).to_dict("records")
                    raise DataValidationError(f"Future rows beyond as_of={cutoff.isoformat()}: {sample}")
                numeric = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
                if not np.isfinite(numeric.to_numpy()).all() or (numeric[["open", "high", "low", "close"]] <= 0).any(axis=None) or (numeric.volume < 0).any():
                    raise DataValidationError("OHLC must be finite/positive and volume finite/non-negative")
                invalid_ohlc = ((numeric.low > numeric[["open", "close", "high"]].min(axis=1)) |
                                (numeric.high < numeric[["open", "close", "low"]].max(axis=1)))
                if invalid_ohlc.any():
                    sample = frame.loc[invalid_ohlc, ["company_id", "symbol", "date", "open", "high", "low", "close", "volume"]].head(10).to_dict("records")
                    raise DataValidationError(f"Invalid OHLC relationship: expected low <= open/close <= high; sample={sample}")
                companies = frame.company_id.astype(str)
                for company, timestamp in zip(companies, dates):
                    previous = last_timestamp_by_company.get(company)
                    if company not in first_timestamp_by_company:
                        first_timestamp_by_company[company] = timestamp
                    if previous is not None:
                        if timestamp <= previous:
                            raise DataValidationError(
                                f"Canonical parquet is not strictly ordered for company_id={company!r}; "
                                "sort by company_id/date before training"
                            )
                        if timestamp.date() == previous.date() and timestamp - previous != pd.Timedelta(minutes=1):
                            raise DataValidationError(
                                f"Missing minute bar for company_id={company!r} on {timestamp.date()}; "
                                "refusing false continuity"
                            )
                    last_timestamp_by_company[company] = timestamp
                totals.update(companies)
                for field in missing:
                    null = frame[field].isna() | frame[field].astype("string").str.strip().eq("")
                    missing[field].update(companies[null])
        finally:
            progress.close()
        if not rows:
            raise DataValidationError("No rows in parquet dataset")
        return {"rows": rows,
                "min_date": earliest.isoformat() if earliest is not None else None,
                "max_date": latest.isoformat() if latest is not None else None,
                "companies": len(last_timestamp_by_company),
                # Per-company coverage: with 500+ symbols in this dataset, some (recent
                # listings, new additions) may cover a much shorter span than others.
                # A train/val window that's fine for a long-history stock can silently
                # exclude a short-history one via filter_complete_sessions() -- this
                # lets you check that before picking dates, not after wondering why a
                # symbol never showed up in training.
                "date_range_by_company": {
                    company: {"first": first_timestamp_by_company[company].isoformat(),
                              "last": last_timestamp_by_company[company].isoformat()}
                    for company in last_timestamp_by_company
                },
                "null_rate_by_company": {field: {key: n / totals[key] for key, n in counter.items()} for field, counter in missing.items()}}

    def categorical_manifest(self, symbols: list[str] | None = None) -> dict[str, list[str]]:
        """Vocabulary scan stays tiny even when the source has hundreds of millions of rows.

        symbols=None scans the whole dataset's vocabulary (as before). Restricting
        to a subset here must match whatever subset you actually train on --
        the resulting encoders won't have entries for companies outside it, so
        adding more symbols later needs a fresh manifest scan, not the old one."""
        values: dict[str, set[str]] = {name: {"Unknown"} for name in STATIC_CATEGORICALS}
        total_rows = self.dataset.count_rows(filter=self._filter(symbols=symbols))
        progress = tqdm(total=total_rows, desc="Scanning categorical vocabulary", unit="rows", unit_scale=True)
        try:
            for batch in self._scanner(["company_id", "symbol", "sector", "industry", "sub_industry", "exchange"], symbols=symbols).to_batches():
                frame = batch.to_pandas()
                progress.update(len(frame))
                for name in ("company_id", "symbol", "sector", "industry", "sub_industry", "exchange"):
                    values[name].update(_mlflow_safe_category(frame[name]))
        finally:
            progress.close()
        values["market_cap_bucket"].update({"lt_1e8", "1e8_1e9", "1e9_1e10", "1e10_1e11", "ge_1e11"})
        values["minute_of_day"] = {str(i) for i in range(375)}
        values["day_of_week"] = {str(i) for i in range(7)}
        values["is_session_open"] = {"0", "1"}
        values["is_rbi_policy_day"] = {"0", "1"}
        values["price_regime"] = {"trending_up", "trending_down", "range_bound"}
        return {key: sorted(value) for key, value in values.items()}

    def read_period(self, start: str, end: str, max_rows: int, symbols: list[str] | None = None) -> pd.DataFrame:
        """Only materialize a bounded date chunk; an oversized range is an error.

        symbols=None (default) reads every company in [start, end) -- unchanged
        behaviour. Passing a symbol subset is the main lever for fitting a long
        date range in memory: fewer companies over the full history is often far
        more feasible than all companies over a short one (a 530-symbol dataset
        spanning years can be 250M+ rows; 50 symbols over the same years is
        roughly a tenth of that)."""
        pieces: list[pd.DataFrame] = []
        count = 0
        # total is the memory-guard ceiling, not the actual row count for [start, end),
        # so the bar shows how close this chunk is to tripping MemoryGuardError.
        progress = tqdm(total=max_rows, desc=f"Reading {start}..{end}", unit="rows", unit_scale=True)
        try:
            for batch in self._scanner(RAW_COLUMNS, start, end, symbols=symbols).to_batches():
                count += batch.num_rows
                progress.update(min(batch.num_rows, max(max_rows - progress.n, 0)))
                if count > max_rows:
                    raise MemoryGuardError(f"{start}..{end} exceeds {max_rows:,} rows; use a shorter chunk or explicitly raise the limit")
                pieces.append(batch.to_pandas())
        finally:
            progress.close()
        return pd.concat(pieces, ignore_index=True, copy=False) if pieces else pd.DataFrame(columns=RAW_COLUMNS)


def _market_cap_bucket(value: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(value, errors="coerce")
    # Underscore-only labels: pytorch-forecasting stores these as TFT embedding_labels,
    # and Lightning's MLFlowLogger flattens hyperparameters into param names, which MLflow
    # restricts to alphanumerics/underscore/dash/period/space/colon/slash (no "<" or ">").
    labels = ["lt_1e8", "1e8_1e9", "1e9_1e10", "1e10_1e11", "ge_1e11"]
    return pd.cut(numeric, [-np.inf, 1e8, 1e9, 1e10, 1e11, np.inf], labels=labels).astype("string").fillna("Unknown")


def prepare_minute_frame(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Create known and observed features without changing minute granularity."""
    if frame.empty:
        return frame
    data = frame.copy()
    data["date"] = pd.to_datetime(data.date, errors="raise")
    data.sort_values(["company_id", "date"], inplace=True, kind="stable")
    for name in ("company_id", "symbol", "sector", "industry", "sub_industry", "exchange"):
        data[name] = _mlflow_safe_category(data[name])
    data["market_cap_bucket"] = _market_cap_bucket(data.market_cap)
    data["session_date"] = data.date.dt.strftime("%Y-%m-%d")
    data["series_id"] = data.company_id + "::" + data.session_date
    minute = data.date.dt.hour * 60 + data.date.dt.minute
    data["minutes_since_open"] = minute - config.session_open_minute
    data["minutes_to_close"] = config.session_close_minute - minute
    # allow_minutes_after_close lets the caller accept closing-auction bars (e.g.
    # a 15:30 bar when session_close_minute=15:29) without hard-failing ingestion.
    if (data.minutes_since_open < 0).any() or (data.minutes_to_close < -(config.allow_minutes_after_close)).any():
        raise DataValidationError("Rows outside configured session hours; configure boundaries rather than silently filtering")
    data["time_idx"] = data.minutes_since_open.astype(int)
    data["minute_of_day"] = data.minutes_since_open.astype(str)
    data["day_of_week"] = data.date.dt.dayofweek.astype(str)
    data["is_session_open"] = (data.minutes_since_open == 0).astype(int).astype(str)
    grouped = data.groupby("series_id", sort=False)
    data["close_return"] = grouped.close.pct_change().fillna(0.0).clip(-1, 1)
    data["rolling_volatility"] = grouped.close_return.transform(lambda x: x.rolling(config.rolling_volatility_window, min_periods=2).std().fillna(0.0))
    # Market regime: causal fast/slow trailing SMA of close within the session (both
    # min_periods=1, so no lookahead -- the first minute of a session uses just itself).
    # A widening fast-over-slow gap reads as trending; a narrow one reads as range-bound.
    fast_ma = grouped.close.transform(lambda x: x.rolling(config.regime_fast_window, min_periods=1).mean())
    slow_ma = grouped.close.transform(lambda x: x.rolling(config.regime_slow_window, min_periods=1).mean())
    data["trend_strength"] = ((fast_ma - slow_ma) / slow_ma).clip(-0.05, 0.05).fillna(0.0)
    data["price_regime"] = np.select(
        [data["trend_strength"] > config.regime_trend_threshold, data["trend_strength"] < -config.regime_trend_threshold],
        ["trending_up", "trending_down"], default="range_bound",
    )
    # Vectorized continuity check: compute diff within each group simultaneously.
    # The first row of every group produces NaN (expected), so we only flag values
    # that are non-NaN and not equal to 1.  Much faster than a Python loop over groups
    # while still catching frames that were never passed through validate().
    idx_diff = grouped["time_idx"].diff()
    bad = idx_diff.notna() & (idx_diff != 1)
    if bad.any():
        bad_series = data.loc[bad, "series_id"].iloc[0]
        raise DataValidationError(f"Missing/duplicate minute bar in {bad_series!r}; refusing to create false continuity")
    return data


def make_categorical_encoders(manifest: dict[str, list[str]]) -> dict[str, NaNLabelEncoder]:
    encoders: dict[str, NaNLabelEncoder] = {}
    for feature in STATIC_CATEGORICALS + KNOWN_CATEGORICALS + UNKNOWN_CATEGORICALS:
        encoder = NaNLabelEncoder(add_nan=True)
        encoder.fit(pd.Series(manifest[feature], dtype="string"))
        encoders[feature] = encoder
    return encoders


def filter_complete_sessions(data: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Drop any series_id whose row count is below encoder + prediction length.

    Raises DataValidationError if *all* sessions are dropped so callers receive
    an explicit signal rather than a confusing empty-dataset error downstream.
    """
    valid = data.groupby("series_id").size()
    valid = valid[valid >= config.required_session_rows].index
    if len(valid) == 0:
        raise DataValidationError(f"No session has encoder + horizon = {config.required_session_rows} minute rows")
    return data[data.series_id.isin(valid)].copy()


def build_tft_dataset(frame: pd.DataFrame, config: DataConfig, categorical_encoders: dict[str, NaNLabelEncoder] | None = None) -> TimeSeriesDataSet:
    data = prepare_minute_frame(frame, config)
    if data.empty:
        raise DataValidationError("Cannot build a dataset from an empty period")
    data = filter_complete_sessions(data, config)
    data, _coverage = attach_calendar_covariates(data, load_vix_daily(config.macro_vix_csv), config.events_dir)
    # group_ids must list "company_id" before "series_id": TimeSeriesDataSet.__getitem__
    # looks up per-sample scale via GroupNormalizer.get_parameters(groups, self.group_ids),
    # which pairs the *positions* of group_ids with the (filtered) normalizer group names.
    # series_id (company + trading date) is required here so no encoder/decoder window can
    # bridge a session boundary; scale_by_group=True lets the normalizer still fit/lookup by
    # company_id alone (persistent across dates, unlike series_id which never repeats), as
    # long as company_id is the first entry below.
    return TimeSeriesDataSet(data, time_idx="time_idx", target=TARGET, group_ids=["company_id", "series_id"],
        min_encoder_length=config.max_encoder_length, max_encoder_length=config.max_encoder_length,
        min_prediction_length=config.max_prediction_length, max_prediction_length=config.max_prediction_length,
        static_categoricals=STATIC_CATEGORICALS, time_varying_known_categoricals=KNOWN_CATEGORICALS,
        time_varying_known_reals=KNOWN_REALS, time_varying_unknown_reals=OBSERVED_REALS,
        time_varying_unknown_categoricals=UNKNOWN_CATEGORICALS,
        target_normalizer=GroupNormalizer(groups=["company_id"], scale_by_group=True, transformation="softplus"),
        categorical_encoders=categorical_encoders, add_relative_time_idx=True, add_target_scales=True,
        add_encoder_length=True, allow_missing_timesteps=False)


def fit_session_encoder(encoders: dict[str, NaNLabelEncoder], *prepared_frames: pd.DataFrame) -> dict[str, NaNLabelEncoder]:
    """Encode all train/validation session IDs as distinct TFT groups."""
    values = pd.concat([frame["series_id"] for frame in prepared_frames], ignore_index=True).astype("string")
    result = dict(encoders)
    encoder = NaNLabelEncoder(add_nan=True)
    encoder.fit(values)
    result["series_id"] = encoder
    return result

