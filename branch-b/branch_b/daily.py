"""Daily-bar model: the multi-day strategic view the minute model cannot give.

WHY THIS EXISTS, precisely. ``data.py`` builds each training series as
``company_id + "::" + session_date``, so an encoder window can never cross an
NSE session close. That is the right call at minute granularity -- a stock
closing at 1250 and opening at 1290 never traded the 40 rupees in between, and
a minute model that learned from that gap would be learning a fiction. But the
consequence is absolute: at 13:00 the model knows what happened since 09:15
THAT MORNING and nothing before it. Every derived feature resets at the open.
Multi-day trend, momentum, and volatility-regime shifts are unreachable, not
merely under-weighted.

On daily bars the overnight gap IS the bar, so the hazard disappears and a
series can run for years. That makes ``series_id`` unnecessary here: the group
is simply ``company_id``.

The two models are deliberately kept SEPARATE rather than merged. They answer
different questions over different horizons, and a downstream consumer is meant
to read both.

Two things are modelled here that the minute model has no way to express:
  * ``gap_return``  -- the overnight move itself, invisible intraday by design
  * ``true_range``  -- the daily bar's full extent including that gap

``time_idx`` comes from a GLOBAL trading-day index shared by every company (see
``assign_trading_day_index``) rather than a per-company row counter. Two
companies' day 400 must refer to the same calendar date, or the cross-sectional
market/sector features would compare unrelated days.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, NaNLabelEncoder

from .calendars import (
    days_to_monthly_expiry,
    days_to_next_rbi_policy,
    is_monthly_expiry_day,
    is_rbi_policy_day,
)
from .config import DailyConfig
from .data import (
    DataValidationError,
    _market_cap_bucket,
    _mlflow_safe_category,
    compute_macd,
    compute_rsi,
    repair_ohlc_envelope,
    resolve_duplicate_bars,
)
from .regime import REGIME_LABELS, classify_market_regime

# WHAT THE MODEL FORECASTS.
#
# "close" is the original target: an absolute price level. It cannot survive
# out-of-sample drift. GroupNormalizer learns each company's historical mean and
# spread, and a 15m model trained to 2024-06 was asked in 2026-09 about prices
# sitting a median 2.38 sigma above that mean (187 of 466 companies past +3
# sigma). It answered with 0.267x its own training centre -- roughly Rs.196 for
# a Rs.841 stock -- because it cannot express a level it never saw.
#
# "close_return" is the per-bar simple return. It is stationary: 0.3% meant the
# same thing in 2020 as it does today, so the normalizer's statistics stay valid
# as prices drift. Predicting it costs nothing architecturally -- static
# covariates, five quantiles, ten horizons and QuantileLoss are all unchanged.
#
# Env-selectable rather than hard-swapped so the existing daily checkpoint,
# which was trained on "close", still loads and evaluates unchanged.
DAILY_TARGET = os.environ.get("BRANCH_B_TARGET", "close")
if DAILY_TARGET not in ("close", "close_return"):
    raise ValueError(
        f"BRANCH_B_TARGET must be 'close' or 'close_return', got {DAILY_TARGET!r}")
# softplus (log(1 + e^x)) is strictly positive, which is right for a price and
# WRONG for a return: a return is negative about half the time, and forcing
# positivity produced 0 negatives in 560,660 predictions.
DAILY_TARGET_TRANSFORM = "softplus" if DAILY_TARGET == "close" else None
DAILY_STATIC_CATEGORICALS = ["company_id", "symbol", "sector", "industry",
                             "sub_industry", "exchange", "market_cap_bucket"]
DAILY_KNOWN_CATEGORICALS = ["day_of_week", "month", "is_rbi_policy_day", "is_monthly_expiry_day"]
# Categoricals that are ALSO GroupNormalizer groups. These must not carry a nan
# slot -- see make_daily_encoders() for what happens when they do.
DAILY_GROUP_IDS = frozenset({"company_id"})
DAILY_UNKNOWN_CATEGORICALS = ["price_regime", "market_regime"]
DAILY_KNOWN_REALS = ["time_idx", "days_to_next_rbi_policy", "days_to_monthly_expiry"]
DAILY_OBSERVED_REALS = [
    "open", "high", "low", "close", "volume",
    "close_return", "rolling_volatility", "trend_strength",
    "rsi", "macd", "macd_signal", "macd_histogram",
    # Only meaningful on daily bars -- see module docstring.
    "gap_return", "true_range",
    "market_proxy_return", "sector_return", "relative_return",
    # See data.py's OBSERVED_REALS: breadth disambiguates a neutralised 0.0
    # proxy from a genuinely flat market. It matters more here than intraday,
    # because stocks have different last dates by design, so the number of
    # constituents on a trading day changes materially over the corpus.
    "cross_section_breadth", "sector_breadth",
]

# Aggregations that turn minute bars into one daily bar.
_OHLCV_AGGREGATION = {"open": "first", "high": "max", "low": "min",
                      "close": "last", "volume": "sum"}
_STATIC_FIELDS = ["symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"]


def resample_minute_to_daily(frame: pd.DataFrame, ohlc_tolerance: float = 0.02) -> pd.DataFrame:
    """Collapse minute bars to one row per (company, trading date).

    Requires the frame to be the canonical export schema. The daily open is the
    session's FIRST minute open and the close its LAST minute close, which is
    why the frame is sorted by time first -- 'first'/'last' are positional, so
    an unsorted frame would silently produce a wrong bar rather than an error.
    """
    if frame.empty:
        return frame
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data.sort_values(["company_id", "date"], inplace=True, kind="stable")
    # Must happen BEFORE aggregation, and matters more here than in the minute
    # path: volume is SUMMED, so a doubly-ingested session would report double
    # the day's real volume, while high/low would take the extremes across two
    # different price series. The daily bar would be quietly wrong rather than
    # loudly broken -- the worst failure mode.
    data, _duplicate_report = resolve_duplicate_bars(data)
    # Matters here too: the daily high/low are the MAX/MIN across the session,
    # so an artifact bar's bad envelope propagates straight into the daily bar.
    data, _ohlc_report = repair_ohlc_envelope(data, ohlc_tolerance)
    data["session_date"] = data["date"].dt.normalize()

    grouped = data.groupby(["company_id", "session_date"], sort=False)
    daily = grouped.agg(_OHLCV_AGGREGATION).reset_index()
    # Static per-company fields: take the first observed value. They do not vary
    # within a company, so any row would do; 'first' just avoids a second pass.
    statics = data.groupby("company_id", sort=False)[_STATIC_FIELDS].first().reset_index()
    daily = daily.merge(statics, on="company_id", how="left")
    return daily.rename(columns={"session_date": "date"})


def assign_trading_day_index(dates: pd.Series) -> pd.Series:
    """Map each date to its position in the corpus-wide sorted trading calendar.

    A per-company row counter would be wrong in two ways at once: company A's
    day 400 and company B's day 400 would be different calendar dates (breaking
    the cross-sectional features, which join on time_idx), and a company that
    missed a trading day would have its later history silently shifted forward.

    Deriving the calendar from the data rather than from a holiday list means a
    market holiday is simply a date nobody traded -- it never becomes a gap.
    """
    calendar = pd.Index(sorted(pd.to_datetime(dates).unique()))
    return pd.Series(calendar.get_indexer(pd.to_datetime(dates)), index=dates.index)


def prepare_daily_frame(frame: pd.DataFrame, config: DailyConfig) -> pd.DataFrame:
    """Build the daily feature set. Every feature is causal.

    Unlike prepare_minute_frame() this does NOT hard-fail on a missing day.
    A company that IPO'd mid-history, was suspended, or delisted legitimately
    has fewer rows than the calendar, and refusing those would discard most of
    the corpus. Continuity is instead handled by the shared trading-day index
    plus allow_missing_timesteps on the dataset.
    """
    if frame.empty:
        return frame
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data.sort_values(["company_id", "date"], inplace=True, kind="stable")
    for name in ("company_id", "symbol", "sector", "industry", "sub_industry", "exchange"):
        data[name] = _mlflow_safe_category(data[name])
    data["market_cap_bucket"] = _market_cap_bucket(data["market_cap"])

    duplicated = data.duplicated(["company_id", "date"])
    if duplicated.any():
        offender = data.loc[duplicated, ["company_id", "date"]].iloc[0]
        raise DataValidationError(
            f"Duplicate daily bar for {offender.company_id} on {offender.date.date()}; "
            "resample_minute_to_daily() should have produced exactly one row per day"
        )

    data["time_idx"] = assign_trading_day_index(data["date"])
    data["day_of_week"] = data["date"].dt.dayofweek.astype(str)
    data["month"] = data["date"].dt.month.astype(str)

    company = data["company_id"]
    grouped_close = data.groupby(company, sort=False)["close"]
    data["close_return"] = grouped_close.pct_change().fillna(0.0).clip(-1, 1)
    data["rolling_volatility"] = data.groupby(company, sort=False)["close_return"].transform(
        lambda s: s.rolling(config.rolling_volatility_window, min_periods=2).std()).fillna(0.0)

    # The overnight gap: today's open against yesterday's close. This is the
    # single clearest thing the minute model cannot represent -- its encoder is
    # forbidden from spanning the boundary this feature measures.
    previous_close = grouped_close.shift(1)
    data["gap_return"] = ((data["open"] / previous_close) - 1.0).clip(-0.5, 0.5).fillna(0.0)
    # True range includes that gap, unlike a plain high-low spread. Normalised
    # by the previous close so it stays comparable across price scales.
    span = pd.concat([
        data["high"] - data["low"],
        (data["high"] - previous_close).abs(),
        (data["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    data["true_range"] = (span / previous_close).clip(0.0, 0.5).fillna(0.0)

    fast = data.groupby(company, sort=False)["close"].transform(
        lambda s: s.rolling(config.regime_fast_window, min_periods=1).mean())
    slow = data.groupby(company, sort=False)["close"].transform(
        lambda s: s.rolling(config.regime_slow_window, min_periods=1).mean())
    data["trend_strength"] = ((fast - slow) / slow).clip(-0.5, 0.5).fillna(0.0)
    data["price_regime"] = np.select(
        [data["trend_strength"] > config.regime_trend_threshold,
         data["trend_strength"] < -config.regime_trend_threshold],
        ["trending_up", "trending_down"], default="range_bound")

    # Grouped on company_id, NOT on a per-day key: continuity across days is
    # exactly what this model is for, so these must not reset.
    data["rsi"] = compute_rsi(data["close"], company, config.rsi_window)
    data["macd"], data["macd_signal"], data["macd_histogram"] = compute_macd(
        data["close"], company, config.macd_fast_window, config.macd_slow_window,
        config.macd_signal_window)

    # The 8-state taxonomy, graded against each company's OWN trailing history
    # (grouped on company_id, so it spans days -- which is the point of this
    # model). Defaults in regime.py are already tuned for daily bars.
    data["market_regime"] = classify_market_regime(
        data["trend_strength"], data["rolling_volatility"], company,
        weak_trend=config.regime_trend_threshold,
        strong_trend=config.regime_trend_threshold * 3.0,
        volatility_window=config.regime_slow_window,
    )

    _attach_daily_cross_sectional(data, config)

    join_date = data["date"]
    data["days_to_next_rbi_policy"] = days_to_next_rbi_policy(join_date)
    data["is_rbi_policy_day"] = is_rbi_policy_day(join_date)
    data["days_to_monthly_expiry"] = days_to_monthly_expiry(join_date)
    data["is_monthly_expiry_day"] = is_monthly_expiry_day(join_date)
    return data


def _attach_daily_cross_sectional(data: pd.DataFrame, config: DailyConfig) -> None:
    """Market and sector co-movement per trading day, in place.

    Same caveats as the minute model's version: equal-weighted (because
    `company.market_cap` is entirely NULL in the source), and dependent on WHICH
    companies are in the frame. Below the floor these are neutralised to 0.0
    rather than averaging a handful of stocks into a fictional "market".
    """
    import warnings

    per_day = data.groupby("time_idx", sort=False)["close_return"]
    breadth = per_day.transform("size")
    thin = breadth < config.min_companies_for_cross_section
    if thin.any():
        warnings.warn(
            f"{int(thin.sum()):,} of {len(data):,} daily rows have fewer than "
            f"{config.min_companies_for_cross_section} companies on their trading day; "
            "market_proxy_return/sector_return are neutralised to 0.0 there.",
            UserWarning, stacklevel=3)
    data["market_proxy_return"] = per_day.transform("mean").where(~thin, 0.0).fillna(0.0)
    sector_daily = data.groupby(["sector", "time_idx"], sort=False, observed=True)["close_return"]
    data["sector_return"] = sector_daily.transform("mean").where(~thin, 0.0).fillna(0.0)
    # True constituent counts, deliberately NOT neutralised -- pairing a 0.0
    # proxy with a small breadth is what lets the model tell "no market data"
    # from "market was flat".
    data["cross_section_breadth"] = breadth.astype("float32")
    data["sector_breadth"] = sector_daily.transform("size").astype("float32")
    data["relative_return"] = data["close_return"] - data["market_proxy_return"]


def daily_categorical_manifest(data: pd.DataFrame) -> dict[str, list[str]]:
    """Vocabulary for the daily model, read off a prepared frame."""
    values: dict[str, set[str]] = {}
    for name in ("company_id", "symbol", "sector", "industry", "sub_industry", "exchange"):
        values[name] = set(data[name].astype(str).unique())
    values["market_cap_bucket"] = {"lt_1e8", "1e8_1e9", "1e9_1e10", "1e10_1e11", "ge_1e11", "Unknown"}
    values["day_of_week"] = {str(i) for i in range(7)}
    values["month"] = {str(i) for i in range(1, 13)}
    values["is_rbi_policy_day"] = {"0", "1"}
    values["is_monthly_expiry_day"] = {"0", "1"}
    values["price_regime"] = {"trending_up", "trending_down", "range_bound"}
    values["market_regime"] = set(REGIME_LABELS)
    return {key: sorted(value) for key, value in values.items()}


def make_daily_encoders(manifest: dict[str, list[str]]) -> dict[str, NaNLabelEncoder]:
    """Vocabulary encoders, with NO nan slot on the GroupNormalizer's group id.

    company_id is both a categorical and the group the target is normalised by.
    add_nan=True reserves code 0 for "unknown", shifting every real company up by
    one -- but GroupNormalizer indexes its scale table by the unshifted position,
    so every company silently receives the PRECEDING company's centre and scale.
    Measured on the pilot corpus: corr(scale centre, the series' own price) was
    -0.01 with the nan slot and 0.99 without it. The model then trains against a
    target normalised by an unrelated stock's price level, which is fatal and
    completely silent.

    A group id can never legitimately be NaN -- every window belongs to a known
    company -- so the slot buys nothing. An unseen company now raises instead of
    being mapped to a meaningless scale, which is the better failure.
    """
    encoders: dict[str, NaNLabelEncoder] = {}
    for feature in DAILY_STATIC_CATEGORICALS + DAILY_KNOWN_CATEGORICALS + DAILY_UNKNOWN_CATEGORICALS:
        encoder = NaNLabelEncoder(add_nan=feature not in DAILY_GROUP_IDS)
        encoder.fit(pd.Series(manifest[feature], dtype="string"))
        encoders[feature] = encoder
    return encoders


def filter_sufficient_history(data: pd.DataFrame, config: DailyConfig) -> pd.DataFrame:
    """Drop companies with fewer bars than encoder + horizon.

    Raises rather than returning empty so the caller gets a diagnosable signal
    instead of a confusing failure deeper inside TimeSeriesDataSet.
    """
    counts = data.groupby("company_id").size()
    keep = counts[counts >= config.required_history].index
    if len(keep) == 0:
        raise DataValidationError(
            f"No company has the {config.required_history} daily bars needed for "
            f"encoder({config.max_encoder_length}) + horizon({config.max_prediction_length})")
    return data[data.company_id.isin(keep)].copy()


def build_daily_dataset(frame: pd.DataFrame, config: DailyConfig,
                        categorical_encoders: dict[str, NaNLabelEncoder] | None = None) -> TimeSeriesDataSet:
    data = prepare_daily_frame(frame, config)
    if data.empty:
        raise DataValidationError("Cannot build a daily dataset from an empty frame")
    data = filter_sufficient_history(data, config)
    return TimeSeriesDataSet(
        data, time_idx="time_idx", target=DAILY_TARGET,
        # company_id alone -- no session key. That absence IS this model.
        group_ids=["company_id"],
        min_encoder_length=config.max_encoder_length, max_encoder_length=config.max_encoder_length,
        min_prediction_length=config.max_prediction_length,
        max_prediction_length=config.max_prediction_length,
        static_categoricals=DAILY_STATIC_CATEGORICALS,
        time_varying_known_categoricals=DAILY_KNOWN_CATEGORICALS,
        time_varying_known_reals=DAILY_KNOWN_REALS,
        time_varying_unknown_reals=DAILY_OBSERVED_REALS,
        time_varying_unknown_categoricals=DAILY_UNKNOWN_CATEGORICALS,
        # `softplus` is DELIBERATE and must stay. DAILY_TARGET is "close" -- a
        # raw price, which is strictly positive -- so softplus (log(1 + e^x))
        # enforces a constraint the data genuinely has.
        #
        # It was briefly removed on the theory that the target was a signed
        # relative return. It is not. The removal let the model emit negative
        # prices: 15.74% of a 15m probe's forecasts, down to -Rs.7,878. The
        # "0 negatives in 560,660 predictions" that prompted the removal was
        # correct behaviour for a price, not a bug.
        #
        # scale_by_group: per-company scaling is what stops a Rs.30,000 stock
        # dominating a Rs.50 one.
        target_normalizer=GroupNormalizer(groups=["company_id"], scale_by_group=True,
                                          transformation=DAILY_TARGET_TRANSFORM),
        categorical_encoders=categorical_encoders,
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        # Unlike the minute model, a missing timestep here is normal: IPOs,
        # suspensions and delistings all mean a company legitimately has no bar
        # on some trading days the rest of the market traded.
        allow_missing_timesteps=True,
    )


def build_daily_corpus(source: Path, destination: Path) -> dict:
    """Resample every per-stock minute Parquet into a single daily Parquet.

    Streams one source file at a time. The minute corpus is ~243M rows and will
    not fit in memory, but each stock's daily history is a few thousand rows, so
    the accumulated result comfortably does.
    """
    source, destination = Path(source), Path(destination)
    files = sorted(source.glob("*.parquet"))
    if not files:
        raise DataValidationError(f"No Parquet files found in {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    pieces, skipped = [], {}
    for position, path in enumerate(files, start=1):
        minute = pd.read_parquet(path)
        if minute.empty:
            skipped[path.stem] = "no rows"
            continue
        daily = resample_minute_to_daily(minute)
        pieces.append(daily)
        print(f"[{position}/{len(files)}] {path.stem}: {len(minute):,} minute -> "
              f"{len(daily):,} daily bars", flush=True)
    if not pieces:
        raise DataValidationError("Every source file was empty")

    corpus = pd.concat(pieces, ignore_index=True)
    corpus.sort_values(["company_id", "date"], inplace=True, kind="stable")
    corpus.to_parquet(destination, index=False)
    return {
        "output": str(destination),
        "companies": int(corpus["company_id"].nunique()),
        "rows": int(len(corpus)),
        "first_date": str(corpus["date"].min()),
        "last_date": str(corpus["date"].max()),
        "skipped": skipped,
    }
