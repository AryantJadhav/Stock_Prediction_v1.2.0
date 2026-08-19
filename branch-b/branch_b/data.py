"""Memory-bounded Parquet loading and TFT feature construction.

Target is minute close price.  ``series_id`` includes company and trading date,
so no encoder/decoder window can bridge an overnight or weekend session gap.
"""
from __future__ import annotations

import re
import warnings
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
from .regime import REGIME_LABELS, classify_market_regime

TARGET = "close"
STATIC_CATEGORICALS = ["company_id", "symbol", "sector", "industry", "sub_industry", "exchange", "market_cap_bucket"]
# is_rbi_policy_day is known ahead of time (RBI's calendar is public); price_regime is not
# (it's derived from price history up to "now"), so it lives in UNKNOWN_CATEGORICALS instead.
KNOWN_CATEGORICALS = ["minute_of_day", "day_of_week", "is_session_open", *covariates.CALENDAR_KNOWN_CATEGORICALS]
# price_regime (3 states) is kept alongside market_regime (8 states) rather than
# replaced: existing checkpoints carry an encoder fitted on its vocabulary, and
# silently changing the values under that name would remap embedding rows.
UNKNOWN_CATEGORICALS = ["price_regime", "market_regime"]
# Categoricals that are ALSO GroupNormalizer groups. These must not carry a nan
# slot -- see make_categorical_encoders() for what happens when they do.
GROUP_ID_CATEGORICALS = frozenset({"company_id"})
KNOWN_REALS = ["time_idx", "minutes_since_open", "minutes_to_close", *covariates.CALENDAR_KNOWN_REALS]
OBSERVED_REALS = [
    "open", "high", "low", "close", "volume", "close_return", "rolling_volatility", "trend_strength",
    # Technical indicators -- all ratios or bounded oscillators, never raw
    # prices, so they stay comparable across companies. See
    # _attach_technical_indicators().
    "rsi", "macd", "macd_signal", "macd_histogram", "vwap_distance",
    # Cross-sectional context: how the market and this stock's sector are
    # moving at the same minute. See _attach_cross_sectional() for why these
    # are equal-weighted and what makes them frame-dependent.
    "market_proxy_return", "sector_return", "relative_return",
    # How many companies actually formed that context. Without these, a
    # neutralised 0.0 proxy is indistinguishable from a genuinely flat market,
    # and the model would learn "the market did not move" with full confidence
    # on timestamps where there simply was no market to measure. Stocks legitimately
    # have different end dates, so breadth varies over time by design.
    "cross_section_breadth", "sector_breadth",
]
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
        # company_id is the file stem in the per-stock layout, which makes symbol
        # validation free. None for a single-file corpus, where it is unknowable
        # without a scan and _check_symbols therefore skips.
        self.available = {path.stem for path in sources} if isinstance(sources, list) else None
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
            # Matched against company_id AND symbol, because those stopped being
            # the same string. The exporter originally wrote the table name into
            # both; it now writes the real NSE ticker into `symbol` (M&M, not
            # `mm`), so filtering on `symbol` alone silently matched nothing for
            # every caller passing table names -- which is what the whole CLI
            # does. company_id is still the table name and is the stable join
            # key, so it is the reliable side; symbol is accepted too so callers
            # passing real tickers keep working.
            requested = list(symbols)
            right = ds.field("company_id").isin(requested) | ds.field("symbol").isin(requested)
            predicate = right if predicate is None else predicate & right
        return predicate

    def _check_symbols(self, symbols: list[str] | None) -> None:
        """Fail loudly on a symbol that matches no file.

        A typo used to shrink the result set instead of erroring, so a training
        run could "succeed" on a fraction of the data it was asked for. The
        per-stock layout makes this check free: company_id is the file stem.
        """
        if not symbols or self.available is None:
            return
        unknown = [name for name in symbols
                   if name not in self.available and name.lower() not in self.available]
        if unknown:
            raise DataValidationError(
                f"{len(unknown)} requested symbol(s) match no Parquet file in {self.path}: "
                f"{sorted(unknown)[:10]}. Symbols are the per-stock file names "
                f"(e.g. 'reliance', 'bajaj-auto'), not necessarily the NSE ticker."
            )

    def _scanner(self, columns: list[str], start: str | None = None, end: str | None = None, *,
                 symbols: list[str] | None = None, use_threads: bool = True,
                 batch_readahead: int | None = None, fragment_readahead: int | None = None):
        """batch_readahead/fragment_readahead cap how much the scanner buffers ahead.

        Arrow's defaults (16 batches, 4 fragments) are tuned for throughput and
        scale with core count, which on a many-core box reading 500+ per-stock
        files means a lot of decoded string data resident at once. Passing lower
        values trades some speed for a much smaller peak footprint -- see
        categorical_manifest(), which was killed by exactly this.
        """
        predicate = self._filter(start, end, symbols)
        extra = {}
        if batch_readahead is not None:
            extra["batch_readahead"] = batch_readahead
        if fragment_readahead is not None:
            extra["fragment_readahead"] = fragment_readahead
        return self.dataset.scanner(columns=columns, filter=predicate, batch_size=self.batch_size,
                                    use_threads=use_threads, **extra)

    def validate(self, as_of: str | date | datetime, symbols: list[str] | None = None,
                 ohlc_tolerance: float = 0.02) -> dict[str, Any]:
        """Fail loudly on future dates and invalid bars; reports static null rate by company.

        symbols=None (default) validates the whole dataset, as before. Passing a
        symbol subset restricts the scan to just those -- useful when you're only
        about to train on a handful of stocks and don't want to pay the cost of
        validating all 500+ every run."""
        self._check_symbols(symbols)
        # A date-only --as-of is a trading-day cutoff, rather than midnight at
        # the beginning of that day. Preserve timestamp precision when one is
        # explicitly supplied.
        cutoff = _timestamp(as_of)
        if isinstance(as_of, str) and len(as_of) == 10:
            cutoff = cutoff + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        totals: Counter[str] = Counter()
        missing: dict[str, Counter[str]] = {name: Counter() for name in ("sector", "industry", "sub_industry", "market_cap")}
        # Sparse/illiquid symbols only record a bar when a trade actually happens, so
        # missing minutes are real and expected -- not a data-quality bug. Genuine
        # continuity is still enforced per-chunk in prepare_minute_frame() at build time
        # (any session with a gap is dropped there), so counting gaps here instead of
        # aborting the whole preflight doesn't weaken that guarantee.
        minute_gaps: Counter[str] = Counter()
        # Sessions ingested twice. Reported rather than raised -- see the note
        # at the check itself.
        duplicate_bars: Counter[str] = Counter()
        # Bars whose OHLC envelope misses their own body by less than the repair
        # tolerance -- clamped at build time, counted here so they stay visible.
        ohlc_artifacts: Counter[str] = Counter()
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
                # Graded rather than binary. A bar whose envelope misses its own
                # body by a fraction of a percent is a feed artifact that
                # repair_ohlc_envelope() clamps at build time, so aborting the
                # preflight over it would block training on data the builder
                # handles fine. A large miss is still corruption and still stops
                # the run -- the distinction is the whole point.
                envelope_error = ohlc_envelope_error(numeric)
                corrupt = envelope_error > ohlc_tolerance
                if corrupt.any():
                    sample = frame.loc[corrupt, ["company_id", "symbol", "date", "open", "high", "low", "close", "volume"]].head(10).to_dict("records")
                    raise DataValidationError(
                        f"Invalid OHLC relationship beyond the {ohlc_tolerance:.1%} repair "
                        f"tolerance (worst {envelope_error.max():.2%}); expected "
                        f"low <= open/close <= high; sample={sample}")
                repairable = envelope_error > 0
                if repairable.any():
                    ohlc_artifacts.update(companies_for_ohlc := frame.loc[repairable, "company_id"].astype(str))
                    del companies_for_ohlc
                companies = frame.company_id.astype(str)
                for company, timestamp in zip(companies, dates):
                    previous = last_timestamp_by_company.get(company)
                    if company not in first_timestamp_by_company:
                        first_timestamp_by_company[company] = timestamp
                    if previous is not None:
                        # A repeated timestamp and a backwards one are different
                        # faults with different fixes, and conflating them sends
                        # the reader to the wrong one: the original message said
                        # "sort by company_id/date", but sorting cannot remove a
                        # duplicate. Two bars for the same minute means the
                        # source has two rows for it -- often the same session
                        # ingested twice, possibly with DIFFERENT prices, which
                        # only a human can adjudicate.
                        if timestamp == previous:
                            # Counted, not fatal -- same reasoning as minute_gaps
                            # above. A repeated minute means the session was
                            # ingested twice; resolve_duplicate_bars() picks the
                            # copy continuous with the neighbouring sessions at
                            # build time, so aborting the whole preflight here
                            # would block training on data the builder can
                            # actually handle. The count surfaces in the report
                            # so it stays visible rather than silently absorbed.
                            duplicate_bars[company] += 1
                            continue
                        if timestamp < previous:
                            raise DataValidationError(
                                f"Canonical parquet is not strictly ordered for company_id={company!r}: "
                                f"{timestamp} follows {previous}; sort by company_id/date before training"
                            )
                        if timestamp.date() == previous.date() and timestamp - previous != pd.Timedelta(minutes=1):
                            minute_gaps[company] += 1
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
                "minute_gaps_by_company": dict(minute_gaps),
                "duplicate_bars_by_company": dict(duplicate_bars),
                "ohlc_artifacts_by_company": dict(ohlc_artifacts),
                "null_rate_by_company": {field: {key: n / totals[key] for key, n in counter.items()} for field, counter in missing.items()}}

    def categorical_manifest(self, symbols: list[str] | None = None) -> dict[str, list[str]]:
        """Vocabulary scan stays tiny even when the source has hundreds of millions of rows.

        symbols=None scans the whole dataset's vocabulary (as before). Restricting
        to a subset here must match whatever subset you actually train on --
        the resulting encoders won't have entries for companies outside it, so
        adding more symbols later needs a fresh manifest scan, not the old one."""
        self._check_symbols(symbols)
        values: dict[str, set[str]] = {name: {"Unknown"} for name in STATIC_CATEGORICALS}
        total_rows = self.dataset.count_rows(filter=self._filter(symbols=symbols))
        progress = tqdm(total=total_rows, desc="Scanning categorical vocabulary", unit="rows", unit_scale=True)
        try:
            fields = ("company_id", "symbol", "sector", "industry", "sub_industry", "exchange")
            # Readahead is capped here (and not elsewhere) because this scan is
            # the widest string read in the pipeline: six text columns over the
            # entire corpus. With Arrow's defaults it buffered enough decoded
            # string batches to get the container SIGKILLed on a 8 GB engine.
            for batch in self._scanner(list(fields), symbols=symbols,
                                       batch_readahead=2, fragment_readahead=1).to_batches():
                progress.update(batch.num_rows)
                for position, name in enumerate(fields):
                    # Deduplicate BEFORE sanitizing and before touching the set.
                    # These are per-stock files, so a 131k-row batch almost always
                    # holds a single distinct value per column -- cleaning the full
                    # column first meant building 131k strings to learn one of them.
                    distinct = batch.column(position).unique().to_pandas()
                    values[name].update(_mlflow_safe_category(distinct))
        finally:
            progress.close()
        values["market_cap_bucket"].update({"lt_1e8", "1e8_1e9", "1e9_1e10", "1e10_1e11", "ge_1e11"})
        values["minute_of_day"] = {str(i) for i in range(375)}
        values["day_of_week"] = {str(i) for i in range(7)}
        values["is_session_open"] = {"0", "1"}
        values["is_rbi_policy_day"] = {"0", "1"}
        values["is_monthly_expiry_day"] = {"0", "1"}
        values["price_regime"] = {"trending_up", "trending_down", "range_bound"}
        values["market_regime"] = set(REGIME_LABELS)
        return {key: sorted(value) for key, value in values.items()}

    def read_period(self, start: str, end: str, max_rows: int, symbols: list[str] | None = None) -> pd.DataFrame:
        """Only materialize a bounded date chunk; an oversized range is an error.

        symbols=None (default) reads every company in [start, end) -- unchanged
        behaviour. Passing a symbol subset is the main lever for fitting a long
        date range in memory: fewer companies over the full history is often far
        more feasible than all companies over a short one (a 530-symbol dataset
        spanning years can be 250M+ rows; 50 symbols over the same years is
        roughly a tenth of that)."""
        self._check_symbols(symbols)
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


def compute_rsi(close: pd.Series, groups: pd.Series, window: int) -> pd.Series:
    """Wilder's RSI within each group. Shared by the minute and daily models.

    ``groups`` is what the indicator RESETS on, and it differs by model: the
    minute model groups on series_id (company + trading date, so every session
    warms up fresh), the daily model groups on company_id (history is
    continuous across days, which is the entire point of that model). The maths
    is identical, so it lives here rather than being written twice and drifting.
    """
    delta = close.groupby(groups, sort=False).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / window
    smooth = lambda values: values.groupby(groups, sort=False).transform(
        lambda s: s.ewm(alpha=alpha, adjust=False, min_periods=window).mean())
    average_gain, average_loss = smooth(gain), smooth(loss)
    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))
    # Two distinct zero-loss cases: an unbroken run of gains really is 100,
    # but a FLAT series (no gains and no losses -- common in illiquid bars) has
    # no directional strength at all and must read neutral, not overbought.
    unbroken_gains = (average_loss == 0.0) & (average_gain > 0.0)
    flat = (average_loss == 0.0) & (average_gain == 0.0)
    return rsi.where(~unbroken_gains, 100.0).where(~flat, 50.0).fillna(50.0)


def compute_macd(close: pd.Series, groups: pd.Series, fast: int, slow: int, signal: int,
                 clip: float = 0.05) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD as a FRACTION of the slow EMA, plus its signal line and histogram.

    Expressed as a ratio rather than an absolute spread because this corpus
    spans roughly Rs.10 to Rs.100000 stocks and TimeSeriesDataSet scales the
    reals with one globally-fitted scaler -- a raw MACD line would be dominated
    by whichever companies happen to trade at the largest rupee prices.
    """
    ema = lambda span: close.groupby(groups, sort=False).transform(
        lambda s: s.ewm(span=span, adjust=False).mean())
    ema_fast, ema_slow = ema(fast), ema(slow)
    macd = ((ema_fast - ema_slow) / ema_slow).clip(-clip, clip).fillna(0.0)
    macd_signal = macd.groupby(groups, sort=False).transform(
        lambda s: s.ewm(span=signal, adjust=False).mean()).fillna(0.0)
    return macd, macd_signal, macd - macd_signal


def ohlc_envelope_error(frame: pd.DataFrame) -> pd.Series:
    """How far a bar's high/low envelope fails to contain its own open/close.

    Returned as a FRACTION of the violated price, never absolute currency: two
    paise is a rounding artifact on a Rs.30000 stock and a real break on a
    Rs.8 one. Valid bars score 0.
    """
    body_low = frame[["open", "close"]].min(axis=1)
    body_high = frame[["open", "close"]].max(axis=1)
    low_error = (frame["low"] - body_low).clip(lower=0) / body_low.abs()
    high_error = (body_high - frame["high"]).clip(lower=0) / body_high.abs()
    # An inverted bar (high < low) shows up in both terms, so max() catches it.
    return pd.concat([low_error, high_error], axis=1).max(axis=1).fillna(0.0)


def repair_ohlc_envelope(frame: pd.DataFrame, tolerance: float) -> tuple[pd.DataFrame, dict]:
    """Clamp near-miss OHLC envelopes; still refuse genuinely broken ones.

    The repair itself is the standard one, and matches ``repair_ohlc.py``:
    widen low/high just enough to contain the open and close. What is added
    here is the TOLERANCE, because this project deliberately treats bad OHLC as
    corruption rather than noise, and blanket-clamping would throw that guard
    away.

    Anything above ``tolerance`` is left to raise: a bar whose envelope misses
    its body by tens of percent is not a rounding artifact, and silently
    "fixing" it would manufacture a plausible-looking bar out of corrupt input
    -- the failure mode this codebase is most careful to avoid.
    """
    if frame.empty:
        return frame, {"repaired_bars": 0}
    error = ohlc_envelope_error(frame)
    broken = error > tolerance
    if broken.any():
        columns = ["company_id", "date", "open", "high", "low", "close"]
        available = [name for name in columns if name in frame.columns]
        sample = frame.loc[broken, available].head(5).to_dict("records")
        raise DataValidationError(
            f"{int(broken.sum())} bar(s) have an OHLC envelope missing their own open/close "
            f"by more than {tolerance:.1%} (worst {error.max():.2%}) -- too large to be a feed "
            f"artifact, so this is treated as corruption rather than repaired. Sample={sample}"
        )
    invalid = error > 0
    if not invalid.any():
        return frame, {"repaired_bars": 0}

    data = frame.copy()
    data.loc[invalid, "low"] = np.minimum.reduce([
        data.loc[invalid, "low"], data.loc[invalid, "open"], data.loc[invalid, "close"]])
    data.loc[invalid, "high"] = np.maximum.reduce([
        data.loc[invalid, "high"], data.loc[invalid, "open"], data.loc[invalid, "close"]])
    return data, {"repaired_bars": int(invalid.sum()), "worst_error": float(error.max())}


def resolve_duplicate_bars(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Collapse sessions that were ingested twice, keeping the coherent copy.

    THE PROBLEM. 452 of 529 exported stocks carry two complete recordings of
    2025-01-02 and 2026-01-02 -- every minute of those sessions appears twice,
    with DIFFERENT prices. Left alone this is fatal rather than merely noisy:
    prepare_minute_frame's continuity check sees a repeated time_idx and raises,
    and build() responds by discarding the entire three-month chunk. One bad day
    would cost a quarter of training data.

    THE RULE. For each affected (company, day), the copies are scored on how
    well they join the surrounding sessions:

        |open / previous_close - 1|  +  |next_open / close - 1|

    and the lower score wins. This is decided PER STOCK AND PER DAY on purpose.
    The obvious shortcut -- "keep the higher prices" -- is wrong for 37% of
    cases (327 of 879): in split- and bonus-adjusted names like BAJFINANCE and
    BRITANNIA the continuous copy is the LOWER one, and a blanket rule would
    silently substitute an unadjusted series for the real one.

    Fallbacks, in order, when continuity cannot be judged (the duplicated day
    sits at the edge of the chunk with no neighbour): prefer the copy with more
    bars, then the first. Both are arbitrary but deterministic, and the report
    records which rule fired so the choice is never invisible.

    Returns the de-duplicated frame and a report. Nothing is written to the
    source data -- the raw export keeps both copies.
    """
    if frame.empty:
        return frame, {"duplicate_sessions": 0}
    duplicated = frame.duplicated(["company_id", "date"], keep=False)
    if not duplicated.any():
        return frame, {"duplicate_sessions": 0}

    data = frame.copy()
    data["_day"] = data["date"].dt.normalize()
    data["_copy"] = data.groupby(["company_id", "date"], sort=False).cumcount()

    # Day-level bounds per company, computed from the FIRST copy only so the
    # reference prices are not themselves contaminated by the duplicates.
    clean = data[data["_copy"] == 0]
    bounds = (clean.sort_values("date")
              .groupby(["company_id", "_day"], sort=True)
              .agg(day_open=("open", "first"), day_close=("close", "last")))

    affected = data.loc[duplicated, ["company_id", "_day"]].drop_duplicates()
    drop_index, decisions = [], []
    for company, day in affected.itertuples(index=False):
        try:
            company_days = bounds.loc[company]
        except KeyError:
            continue
        ordered = company_days.index.tolist()
        position = ordered.index(day) if day in ordered else -1
        previous_close = company_days.iloc[position - 1]["day_close"] if position > 0 else np.nan
        next_open = (company_days.iloc[position + 1]["day_open"]
                     if 0 <= position < len(ordered) - 1 else np.nan)

        session = data[(data.company_id == company) & (data._day == day)]
        scored = []
        for copy_id, part in session.groupby("_copy", sort=True):
            part = part.sort_values("date")
            entry = abs(part["open"].iloc[0] / previous_close - 1) if previous_close == previous_close else np.nan
            exit_ = abs(next_open / part["close"].iloc[-1] - 1) if next_open == next_open else np.nan
            score = np.nan if (entry != entry and exit_ != exit_) else np.nansum([entry, exit_])
            scored.append((copy_id, score, len(part), part.index))
        if len(scored) < 2:
            continue

        usable = [row for row in scored if row[1] == row[1]]
        if usable:
            keep, rule = min(usable, key=lambda row: row[1])[0], "continuity"
        else:
            keep, rule = max(scored, key=lambda row: row[2])[0], "bar-count"
        for copy_id, _score, _bars, index in scored:
            if copy_id != keep:
                drop_index.extend(index.tolist())
        decisions.append({"company_id": company, "day": str(day.date()),
                          "kept_copy": int(keep), "rule": rule,
                          "copies": len(scored)})

    resolved = data.drop(index=drop_index).drop(columns=["_day", "_copy"])
    by_rule: Counter[str] = Counter(entry["rule"] for entry in decisions)
    return resolved, {
        "duplicate_sessions": len(decisions),
        "rows_dropped": len(drop_index),
        "resolved_by": dict(by_rule),
        "companies": sorted({entry["company_id"] for entry in decisions}),
        "days": sorted({entry["day"] for entry in decisions}),
    }


def _attach_technical_indicators(data: pd.DataFrame, config: DataConfig, grouped) -> None:
    """RSI, MACD and VWAP distance, in place. Causal and intra-session.

    Every indicator here is expressed as a RATIO or a bounded oscillator, never
    as a raw price. That is deliberate: TimeSeriesDataSet scales
    time_varying_unknown_reals with one globally-fitted scaler, so a raw MACD
    line would be dominated by whichever companies happen to trade at the
    largest rupee prices (this corpus spans roughly Rs.10 to Rs.100000 stocks).
    Ratios put every company on a comparable footing, matching how the existing
    ``trend_strength`` feature is already built.

    Windows are minute counts and all reset at each session open, since
    ``grouped`` is keyed on series_id (company + trading date). An indicator
    therefore spends its warm-up period at the start of every session; the
    neutral fills below (RSI 50, MACD 0) are what the model sees until then.
    """
    series = data["series_id"]

    # Grouped on series_id so every indicator warms up fresh at each session
    # open -- the minute model must never carry state across the overnight gap.
    data["rsi"] = compute_rsi(data["close"], series, config.rsi_window)
    data["macd"], data["macd_signal"], data["macd_histogram"] = compute_macd(
        data["close"], series, config.macd_fast_window, config.macd_slow_window,
        config.macd_signal_window)

    # --- VWAP, expressed as the close's distance from it ---
    typical_price = (data.high + data.low + data.close) / 3.0
    turnover = (typical_price * data.volume).groupby(series, sort=False).cumsum()
    cumulative_volume = data.volume.groupby(series, sort=False).cumsum()
    # Zero cumulative volume (a session opening with untraded bars) leaves VWAP
    # undefined; falling back to the close makes the distance 0, which is the
    # honest "no information yet" value rather than a fabricated deviation.
    vwap = (turnover / cumulative_volume.replace(0, np.nan)).fillna(data.close)
    data["vwap_distance"] = ((data.close / vwap) - 1.0).clip(-0.5, 0.5).fillna(0.0)


def _attach_cross_sectional(data: pd.DataFrame, config: DataConfig) -> None:
    """Market and sector co-movement at each timestamp, in place.

    These are the only features in this module computed ACROSS companies rather
    than within one. Two consequences worth being explicit about:

    * They are equal-weighted, not cap-weighted, because `company.market_cap`
      is entirely NULL in the source database. An equal-weighted mean of the
      exported universe is a proxy for "the market", not the Nifty. The feature
      is named ``market_proxy_return`` rather than ``market_return`` so that
      nothing downstream can mistake it for a real index: no index data is
      fetched, fabricated or implied anywhere in this pipeline.
    * They depend on WHICH companies are in the frame. Training on the full
      corpus and then evaluating on a handful of symbols would compute a
      different "market" from the same code -- a real train/serve skew. Rather
      than silently averaging three stocks into a "market return", timestamps
      thinner than ``min_companies_for_cross_section`` get a neutral 0.0 and a
      warning. Evaluate on the full universe to keep these features meaningful.
    """
    minute_groups = data.groupby("date", sort=False)["close_return"]
    breadth = minute_groups.transform("size")
    market_proxy_return = minute_groups.transform("mean")
    thin = breadth < config.min_companies_for_cross_section
    if thin.any():
        warnings.warn(
            f"{int(thin.sum()):,} of {len(data):,} rows have fewer than "
            f"{config.min_companies_for_cross_section} companies at their timestamp; "
            "market_proxy_return/sector_return are neutralised to 0.0 there. This is expected "
            "for single-symbol runs and means these features carry no signal for them.",
            UserWarning, stacklevel=3,
        )
    data["market_proxy_return"] = market_proxy_return.where(~thin, 0.0).fillna(0.0)
    # Sector membership is only ~82% populated (the rest are literally
    # "Unknown"), so the Unknown bucket behaves as its own pseudo-sector here.
    sector_groups = data.groupby(["sector", "date"], sort=False, observed=True)["close_return"]
    data["sector_return"] = sector_groups.transform("mean").where(~thin, 0.0).fillna(0.0)
    # Breadth is recorded as a feature, not just used for the threshold test, so
    # the model can tell a neutralised proxy from a real flat market. These are
    # the TRUE counts, kept unneutralised: on a thin timestamp the proxy is 0.0
    # and the breadth is small, which is exactly the pairing that disambiguates.
    data["cross_section_breadth"] = breadth.astype("float32")
    data["sector_breadth"] = sector_groups.transform("size").astype("float32")
    # How this stock is moving relative to the market -- the part of its return
    # that is not simply everything moving together.
    data["relative_return"] = data["close_return"] - data["market_proxy_return"]


def prepare_minute_frame(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Create known and observed features without changing minute granularity."""
    if frame.empty:
        return frame
    data = frame.copy()
    data["date"] = pd.to_datetime(data.date, errors="raise")
    data.sort_values(["company_id", "date"], inplace=True, kind="stable")
    # Before anything derived is computed: a doubly-ingested session would
    # otherwise reach the continuity check below as a repeated time_idx, raise,
    # and cost the caller the whole chunk. Resolving here keeps the day.
    data, _duplicate_report = resolve_duplicate_bars(data)
    # Same rationale: a handful of artifact bars must not cost the whole chunk.
    data, _ohlc_report = repair_ohlc_envelope(data, config.ohlc_repair_tolerance)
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
    #
    # Out-of-session bars are DROPPED AND REPORTED rather than fatal. The
    # original stance -- "configure boundaries rather than silently filtering"
    # -- guards against a mis-set session window quietly discarding real data,
    # and that guard is kept by the warning: nothing is silent. But raising
    # here costs the CHUNK, not the row, and this corpus has 133,079 such bars
    # (0.055%) spread over 489 of 529 stocks, clustered at 18:15-18:41 -- hours
    # after the 15:30 close, so plainly not NSE equity session data. Aborting a
    # 3.2M-row month over them means never training at all.
    outside = ((data.minutes_since_open < 0) |
               (data.minutes_to_close < -(config.allow_minutes_after_close)))
    if outside.any():
        offenders = data.loc[outside, "date"].dt.strftime("%H:%M")
        warnings.warn(
            f"Dropped {int(outside.sum()):,} of {len(data):,} rows outside the configured "
            f"session {config.session_open_minute // 60:02d}:{config.session_open_minute % 60:02d}"
            f"-{config.session_close_minute // 60:02d}:{config.session_close_minute % 60:02d} "
            f"(times seen: {sorted(offenders.unique())[:6]}). If these are real trading hours, "
            "widen session_open_minute/session_close_minute rather than accepting the loss.",
            UserWarning, stacklevel=2,
        )
        data = data.loc[~outside].copy()
        if data.empty:
            raise DataValidationError("Every row fell outside the configured session hours")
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
    _attach_technical_indicators(data, config, grouped)
    _attach_cross_sectional(data, config)
    # Intraday thresholds, an order of magnitude tighter than the daily model's:
    # a 3% fast/slow SMA gap is a strong daily trend but never happens inside a
    # single session, so reusing the daily defaults would collapse every minute
    # bar into "sideways".
    data["market_regime"] = classify_market_regime(
        data["trend_strength"], data["rolling_volatility"], data["series_id"],
        weak_trend=config.regime_trend_threshold,
        strong_trend=config.regime_trend_threshold * 3.0,
        volatility_window=config.regime_slow_window,
    )
    # Vectorized continuity check: compute diff within each group simultaneously.
    # The first row of every group produces NaN (expected), so we only flag values
    # that are non-NaN and not equal to 1.  Much faster than a Python loop over groups
    # while still catching frames that were never passed through validate().
    idx_diff = grouped["time_idx"].diff()
    bad = idx_diff.notna() & (idx_diff != 1)
    if bad.any():
        # Drop the offending SESSIONS, not the whole frame.
        #
        # "Refusing to create false continuity" is the right instinct and is
        # preserved exactly: a session with a hole is removed, never stitched.
        # What changes is the blast radius. Raising here propagates to build(),
        # which discards the entire month -- and since all 529 companies have
        # gaps (6,278,519 of them corpus-wide), a single thinly-traded stock
        # took out 3.2M rows of perfectly good data from every chunk. The first
        # 35 chunks of a real run produced ZERO shards for exactly this reason.
        #
        # Dropping per session keeps the other ~528 companies' data for that
        # month while discarding precisely the windows that cannot be trusted.
        # filter_complete_sessions() already removes short sessions on the same
        # principle, so this is consistent rather than novel.
        broken_series = data.loc[bad, "series_id"].unique()
        total_series = data["series_id"].nunique()
        warnings.warn(
            f"Dropped {len(broken_series):,} of {total_series:,} sessions with a missing or "
            f"duplicate minute bar (e.g. {broken_series[0]!r}); the remaining sessions are "
            "unaffected. Gaps are counted per company by validate() as minute_gaps_by_company.",
            UserWarning, stacklevel=2,
        )
        data = data[~data["series_id"].isin(broken_series)].copy()
        if data.empty:
            raise DataValidationError(
                f"Every one of the {total_series:,} sessions in this period has a missing or "
                "duplicate minute bar; nothing is left to build from"
            )
    return data


def make_categorical_encoders(manifest: dict[str, list[str]]) -> dict[str, NaNLabelEncoder]:
    """Vocabulary encoders, with NO nan slot on the GroupNormalizer's group id.

    company_id is the group the target is normalised by. A reserved nan slot at
    code 0 shifts every real company up by one, while GroupNormalizer looks its
    scale table up by the unshifted position -- so each company gets the
    PRECEDING company's centre and scale, and the model trains against a target
    normalised by an unrelated stock. See make_daily_encoders() for the measured
    effect (correlation -0.01 with the slot, 0.99 without).
    """
    encoders: dict[str, NaNLabelEncoder] = {}
    for feature in STATIC_CATEGORICALS + KNOWN_CATEGORICALS + UNKNOWN_CATEGORICALS:
        encoder = NaNLabelEncoder(add_nan=feature not in GROUP_ID_CATEGORICALS)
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

