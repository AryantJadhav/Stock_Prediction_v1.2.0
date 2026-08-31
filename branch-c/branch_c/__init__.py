"""Branch C — Transductive LSTM Memory Branch.

Implements multi-timeframe temporal encoding with transductive memory
re-weighting for 5-day forward return prediction on NSE equities.

Reference papers:
  - Karevan & Suykens (2020), "Transductive LSTM for time-series prediction"
  - Peivandizadeh et al. (2024), IEEE Access Vol 12
"""

__version__ = "0.1.0"
__branch__ = "C"
__model_name__ = "Multi-Timeframe Transductive LSTM"

TIMEFRAMES = ("1m", "3m", "5m", "15m", "45m", "1h", "1d")
