import pandas as pd
from pytorch_forecasting.data import TimeSeriesDataSet
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data import TimeSeriesDataSet

import numpy as np
from datetime import timedelta

# ------------------------------
# Temporal Purging/Embargo Enhancements
# ------------------------------

def calculate_embargo_boundaries(
    frame: pd.DataFrame,
    lookback_window: int,
    forecast_horizon: int,
    target_interval: timedelta,
    train_end_date: str,
    validation_start_date: str,
    embargo_period: timedelta



def validate_dataset_integrity(
    frame: pd.DataFrame,
    config: DataConfig
) -> bool:
    """Validate dataset for future timestamps, duplicates, etc."""
    try:
        # Convert dates to datetime
        frame["date"] = pd.to_datetime(frame["date"])

        # 1. Check for future timestamps
        if any(date > pd.Timestamp.today() for date in frame["date"]):
            raise ValueError("Future timestamps detected in dataset.")

        # 2. Check chronological ordering
        if not frame["date"].is_monotonic_increasing:
            raise ValueError("Dataset not in chronological order.")

        # 3. Check for duplicate timestamps
        if frame["date"].duplicated().any():
            raise ValueError("Duplicate timestamps detected.")

        # 4. Check for missing/invalid timestamps
        expected_dates = pd.date_range(
            start=min(frame["date"]),
            end=max(frame["date"]),
            freq=config.target_interval
        )
        missing_dates = expected_dates[~expected_dates.isin(frame["date"])]
        if not missing_dates.empty:
            raise ValueError(f"Missing {len(missing_dates)} timestamps:")

        # 5. Check train/test temporal overlap
        if config.train_dates and config.test_dates:
            if not validate_temporal_leakage(
                pd.to_datetime(config.train_dates),
                pd.to_datetime(config.test_dates),
                config.forecast_horizon,
                config.target_interval
            ):



# ------------------------------
# Updated Dataset Construction
# ------------------------------

def build_tft_dataset(frame: pd.DataFrame, config: DataConfig, categorical_encoders: dict[str, NaNLabelEncoder] | None = None) -> TimeSeriesDataSet:
    data = prepare_minute_frame(frame, config)
    if data.empty:
        return TimeSeriesDataSet()

    # Run data integrity checks first
    if not validate_dataset_integrity(data, config):
        raise ValueError("Dataset validation failed - training aborted.")

    # Run forecast configuration validation
    if not validate_forecast_config(config):
        raise ValueError(f"Invalid forecast configuration: horizon={config.forecast_horizon}, interval={config.target_interval}")

    # Apply dynamic embargo filtering
    if config.embargo_dates:
        data = filter_embargo_dates(
            data,
            config.lookback_window,
            config.forecast_horizon,
            config.target_interval,
            config.train_end_date,
            config.validation_start_date,
            config.embargo_period
        )

    # Temporal leakage validation
    if config.train_dates and config.test_dates:
        if not validate_temporal_leakage(
            pd.to_datetime(config.train_dates),


    # Proceed with original logic
    ... # [Existing TFT dataset construction code from original file]
            pd.to_datetime(config.test_dates),
            config.forecast_horizon,
            config.target_interval
        ):
            raise ValueError("Temporal leakage detected between train and test sets.")

    # Proceed with original logic
    ... # [Existing TFT dataset construction code from original file]

# ------------------------------
# Forecast Horizon Constraints
# ------------------------------

# Define valid forecast horizon configurations
FORECAST_HORIZON_CONFIGS = [
    {"horizon": 1, "interval": timedelta(days=1)},  # Daily forecast
    {"horizon": 5, "interval": timedelta(days=1)},  # 5-day forecast
    {"horizon": 10, "interval": timedelta(days=1)}, # 10-day forecast
    {"horizon": 30, "interval": timedelta(days=1)}, # 30-day forecast
    {"horizon": 1, "interval": timedelta(days=7)},  # Weekly forecast
    {"horizon": 1, "interval": timedelta(days=30)}  # Monthly forecast
]


def validate_forecast_config(config: DataConfig) -> bool:
    """Validate forecast configuration against predefined constraints."""
    # Check if config matches any valid configuration
    return any(
        config.forecast_horizon == h and 
        config.target_interval == i
        for h, i in FORECAST_HORIZON_CONFIGS
    )
                raise ValueError("Temporal leakage detected between train and test sets.")

        # 6. Check target overlap
        if frame["target"].duplicated().any():
            raise ValueError("Duplicate targets detected.")

        # 7. Check lookback-window overlap
        if any(date < (pd.Timestamp.today() - timedelta(days=config.lookback_window)) for date in frame["date"]):
            raise ValueError("Insufficient lookback window coverage.")

        # 8. Check for invalid OHLC values
        if frame["open"].isnull().any() or frame["high"].isnull().any() or \
           frame["low"].isnull().any() or frame["close"].isnull().any():
            raise ValueError("Invalid OHLC values detected.")

        # 9. Check for invalid volume values
        if (frame["volume"] <= 0).any():
            raise ValueError("Invalid volume values detected.")

        return True
    except Exception as e:
        print(f"DATASET_INVALID: {str(e)}")
        return False

def validate_temporal_leakage(
    train_dates: list[str],
    test_dates: list[str],
    forecast_horizon: int,
    target_interval: timedelta
) -> bool:
    """Check for temporal leakage between train and test sets."""
    # Convert dates to datetime
    train_dates = pd.to_datetime(train_dates)
    test_dates = pd.to_datetime(test_dates)

    # Calculate test set's effective end date
    test_end = test_dates.iloc[-1] + target_interval * forecast_horizon

    # Check for overlap between train and test
    return not any(train_date >= test_end for train_date in train_dates)
) -> tuple[list[str], list[str]]:
    """Calculate embargo dates based on temporal constraints."""
    # Convert dates to datetime for calculations
    frame["date"] = pd.to_datetime(frame["date"])
    train_end = pd.to_datetime(train_end_date)
    validation_start = pd.to_datetime(validation_start_date)

    # Calculate embargo period boundaries
    embargo_start = validation_start - embargo_period
    embargo_end = validation_start - target_interval * forecast_horizon

    # Identify samples overlapping with embargo period
    embargo_mask = (frame["date"] >= embargo_start) & (frame["date"] <= embargo_end)
    embargo_dates = frame[embargo_mask]["date"].dt.strftime("%Y-%m-%d").tolist()

    # Calculate lookback window overlap boundaries
    lookback_start = train_end - timedelta(days=lookback_window)
    lookback_end = train_end

    # Identify samples overlapping with lookback window
    lookback_mask = (frame["date"] >= lookback_start) & (frame["date"] <= lookback_end)
    lookback_dates = frame[lookback_mask]["date"].dt.strftime("%Y-%m-%d").tolist()

    return embargo_dates, lookback_dates


def filter_embargo_dates(
    frame: pd.DataFrame,
    lookback_window: int,
    forecast_horizon: int,
    target_interval: timedelta,
    train_end_date: str,
    validation_start_date: str,
    embargo_period: timedelta
) -> pd.DataFrame:
    """Filter out rows with dates in embargo periods."""
    # Calculate embargo dates dynamically
    embargo_dates, lookback_dates = calculate_embargo_boundaries(
        frame,
        lookback_window,
        forecast_horizon,
        target_interval,
        train_end_date,
        validation_start_date,
        embargo_period
    )

    # Combine embargo and lookback dates
    embargo_mask = ~frame["date"].isin(embargo_dates + lookback_dates)
    return frame[embargo_mask]
import pandas as pd
from pytorch_forecasting.data import TimeSeriesDataSet
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data import TimeSeriesDataSet

def filter_embargo_dates(frame: pd.DataFrame, embargo_dates: list[str]) -> pd.DataFrame:
    """Filter out rows with dates in embargo_dates."""
    if not embargo_dates:
        return frame
    embargo_mask = ~frame["date"].isin(embargo_dates)
    return frame[embargo_mask]

def validate_temporal_leakage(train_dates: list[str], test_dates: list[str]) -> bool:
    """Check for temporal leakage between train and test sets."""
    return not any(test_date in train_dates for test_date in test_dates)

def build_tft_dataset(frame: pd.DataFrame, config: DataConfig, categorical_encoders: dict[str, NaNLabelEncoder] | None = None) -> TimeSeriesDataSet:
    data = prepare_minute_frame(frame, config)
    if data.empty:
        return TimeSeriesDataSet()
    # Apply embargo filtering
    if config.embargo_dates:
        data = filter_embargo_dates(data, config.embargo_dates)
    # Temporal leakage validation
    if config.train_dates and config.test_dates:
        if not validate_temporal_leakage(config.train_dates, config.test_dates):
            raise ValueError("Temporal leakage detected between train and test sets.")
    # Proceed with original logic
    ... # [Existing TFT dataset construction code from original file]