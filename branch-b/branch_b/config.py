from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# Which reporting horizons are valid for each timeframe Branch B trains on.
#
# A horizon is only meaningful in the UNITS of the model that produced it, and
# only if it falls inside that model's forecast length. "60" means 60 minutes to
# the intraday model and 60 TRADING DAYS to the daily one -- roughly three
# months -- which is why these are not interchangeable and must never be
# hardcoded in a shared place.
#
#   minute : one step = one minute, forecast length 60  -> 15/30/45/60 minutes
#   daily  : one step = one trading day, forecast length 10 -> 1/2/5/10 days
#
# validate_horizons() is the single gate; both the feature export and any future
# timeframe must go through it rather than trusting a literal.
TIMEFRAMES: dict[str, dict] = {
    "minute": {"unit": "minutes", "forecast_length": 60, "horizons": (15, 30, 45, 60)},
    "daily": {"unit": "trading days", "forecast_length": 10, "horizons": (1, 2, 5, 10)},
}


def validate_horizons(timeframe: str, horizons, forecast_length: int | None = None) -> list[int]:
    """Reject horizons that are meaningless for the model that produced them.

    Asking for minute 90 of a 60-minute forecast, or day 30 of a 10-day one, is
    a silent nonsense otherwise: the caller gets whatever the last step happened
    to be, labelled with a horizon that never existed.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"unknown timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    spec = TIMEFRAMES[timeframe]
    limit = forecast_length if forecast_length is not None else spec["forecast_length"]
    horizons = [int(h) for h in horizons]
    invalid = [h for h in horizons if h < 1 or h > limit]
    if invalid:
        raise ValueError(
            f"horizons {invalid} are outside the {timeframe} model's {limit}-step forecast "
            f"(unit: {spec['unit']}). Valid range is 1..{limit}."
        )
    return sorted(set(horizons))


@dataclass(frozen=True)
class DataConfig:
    """Window settings are in NSE trading minutes, never calendar days."""

    parquet_path: Path
    # Four hours of intraday context + one forecast hour: strategic but tractable.
    max_encoder_length: int = 240
    max_prediction_length: int = 60
    session_open_minute: int = 9 * 60 + 15
    session_close_minute: int = 15 * 60 + 29
    # Number of minutes *past* session_close_minute that are still accepted.
    # Default 0 matches the original strict behaviour.  Set to 1 to allow a
    # 15:30 closing-auction bar when session_close_minute=15:29.
    allow_minutes_after_close: int = 0
    rolling_volatility_window: int = 30
    # Technical indicators, all computed causally within a single session (see
    # data.py). Windows are in MINUTES, not days -- the conventional 14/12/26/9
    # daily-bar parameters are reused as minute counts because the series here
    # is minute bars; they are short enough to warm up well inside one session.
    rsi_window: int = 14
    macd_fast_window: int = 12
    macd_slow_window: int = 26
    macd_signal_window: int = 9
    # Cross-sectional features (market/sector return) are averages ACROSS the
    # companies present in the frame, so they only mean "the market" when the
    # frame actually holds a market. Below this many companies at a timestamp
    # they are emitted as a neutral 0.0 rather than a misleading average of a
    # handful of stocks -- see the warning in prepare_minute_frame().
    min_companies_for_cross_section: int = 20
    # An OHLC bar whose high/low envelope fails to contain its own open/close by
    # LESS than this fraction is treated as a feed artifact and clamped; anything
    # worse is treated as corruption and still hard-fails.
    #
    # Calibration, not a guess: the corpus holds exactly 103 such bars out of
    # 243,377,706 -- every one at 09:15:00 on 2024-06-25, the opening minute of a
    # single morning where the opening tick evidently came from a different
    # source than the high/low. The worst is 0.88%, so 2% clamps every observed
    # artifact with headroom while still catching a genuinely inverted bar.
    ohlc_repair_tolerance: float = 0.02
    max_rows_per_materialization: int = 2_000_000
    # Market regime: fast/slow trailing SMA of close, both causal (no lookahead).
    regime_fast_window: int = 15
    regime_slow_window: int = 45
    # Relative gap between fast/slow SMA beyond which a session counts as trending.
    regime_trend_threshold: float = 0.0015
    # Optional daily macro/event joins -- None disables the corresponding covariate
    # (it still appears in the schema, filled with a neutral default) rather than
    # erroring, so existing callers that don't pass these keep working unchanged.
    macro_vix_csv: Path | None = None
    events_dir: Path | None = None
    rbi_policy_horizon_cap: int = 60
    # Admin-maintained RBI MPC calendar. None keeps calendars.py's built-in
    # tuple, so existing callers are unaffected.
    rbi_calendar_csv: Path | None = None

    @property
    def required_session_rows(self) -> int:
        return self.max_encoder_length + self.max_prediction_length


@dataclass(frozen=True)
class DailyConfig:
    """Settings for the DAILY-bar model. Windows are in trading days.

    This model exists because the minute model structurally cannot see past
    today: its series_id is (company, trading date), so its encoder never
    crosses a session close. That boundary is correct there -- an overnight gap
    is not a price move a minute-level model should learn from -- but it means
    multi-day trend, momentum and regime shifts are simply unreachable.

    On daily bars the overnight gap IS the bar, so the boundary problem
    disappears and a series can run for years. The two models are complementary
    and are meant to be kept side by side, not merged.
    """

    parquet_path: Path
    # ~4.5 months of context to forecast ~2 trading weeks ahead.
    max_encoder_length: int = 90
    max_prediction_length: int = 10
    rolling_volatility_window: int = 20
    # Regime windows are the daily analogue of the minute model's 15/45: roughly
    # one trading month against one trading quarter. The threshold is far wider
    # (2% vs 0.15%) because daily SMAs separate much further than intraday ones.
    regime_fast_window: int = 20
    regime_slow_window: int = 60
    regime_trend_threshold: float = 0.02
    # Conventional daily-bar parameters, used here at their intended granularity
    # (the minute model reuses the same numbers as minute counts).
    rsi_window: int = 14
    macd_fast_window: int = 12
    macd_slow_window: int = 26
    macd_signal_window: int = 9
    min_companies_for_cross_section: int = 20
    max_rows_per_materialization: int = 5_000_000
    macro_vix_csv: Path | None = None
    rbi_calendar_csv: Path | None = None

    @property
    def required_history(self) -> int:
        return self.max_encoder_length + self.max_prediction_length


@dataclass(frozen=True)
class ModelConfig:
    # Five quantiles, not three. The median is the point forecast; the 0.1/0.9
    # pair gives the 80% interval evaluate.py calibrates against; and the
    # 0.25/0.75 pair exists so the forecast distribution has enough resolution
    # to derive a direction probability from (three points is too coarse -- the
    # answer ends up dominated by the interpolation rule rather than the model).
    # MUST stay sorted ascending: evaluate.py and the feature export locate the
    # median and the interval bounds by position in this tuple.
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
    hidden_size: int = 48
    attention_head_size: int = 4
    dropout: float = 0.15
    learning_rate: float = 3e-4
    batch_size: int = 128
    gradient_accumulation: int = 4
    max_epochs: int = 20
    num_workers: int = 4
    early_stopping_patience: int = 5
    # NOT "16-mixed". fp16 tops out at 65504, and this model regresses raw NSE
    # prices reaching ~Rs.100000, so intermediate activations overflow to inf.
    # pytorch-forecasting then replaces the non-finite loss with the CONSTANT
    # 1e9 ("Loss is not finite. Resetting it to 1e9"), which carries no grad_fn,
    # and Lightning dies on backward with "element 0 of tensors does not require
    # grad". Measured on shard chunk-00030: fp16 detaches at batch 1 regardless
    # of mask_bias, while 32-true runs clean and the loss descends 870 -> 652
    # over 25 steps. "bf16-mixed" also avoids the overflow (same exponent range
    # as fp32, ~1.5 GB peak) and is the faster option if throughput matters more
    # than the last bit of mantissa precision.
    precision: str = "32-true"
    log_every_n_steps: int = 25
    output_dir: Path = field(default_factory=lambda: Path("artifacts"))
