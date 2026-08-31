# Branch C — Data Schema Specification

> **Locked Timeframes:** `1m`, `3m`, `5m`, `15m`, `45m`, `1h`, `1d`

---

## 1. Raw Parquet Input Schema

Each timeframe directory under `--data-root` contains one Parquet file per stock (`<company_id>.parquet` or `<symbol>.parquet`):

| Column | Type | Description |
| :--- | :--- | :--- |
| `timestamp` | `datetime64[ns]` | Bar start timestamp (IST, 09:15 to 15:29) |
| `company_id` | `int64` / `string` | Unique stock identifier |
| `open` | `float64` | Opening price in INR |
| `high` | `float64` | High price in INR |
| `low` | `float64` | Low price in INR |
| `close` | `float64` | Closing price in INR |
| `volume` | `int64` | Bar trading volume in shares |

---

## 2. Feature Engineering Schema (12 Features per Timeframe)

| Index | Feature Name | Formula / Description | Justification |
| :--- | :--- | :--- | :--- |
| 0 | `open` | Normalized open price | Base OHLCV |
| 1 | `high` | Normalized high price | Base OHLCV |
| 2 | `low` | Normalized low price | Base OHLCV |
| 3 | `close` | Normalized close price | Base OHLCV |
| 4 | `volume` | Normalized volume | Base OHLCV |
| 5 | `log_return` | $\ln(Close_t / Close_{t-1})$ | Scale-independent price delta |
| 6 | `range_pct` | $(High_t - Low_t) / Close_t$ | Local volatility proxy |
| 7 | `volume_change` | $\ln(Vol_t / Vol_{t-1})$ | Institutional flow surge |
| 8 | `close_to_vwap` | $(Close_t - VWAP_t) / Close_t$ | Liquidity price anchor |
| 9 | `rsi` | Wilder's RSI(14) | Momentum oscillator |
| 10 | `macd` | $EMA_{12}(Close) - EMA_{26}(Close)$ | Trend-following momentum |
| 11 | `macd_signal_line` | $EMA_9(MACD)$ | MACD signal crossover |

---

## 3. Sequence Lengths & Window Spans

| Timeframe | Config Key | Default Bars | Historical Temporal Span |
| :--- | :--- | :--- | :--- |
| **1m** | `seq_1m` | 374 | ~1 full trading day |
| **3m** | `seq_3m` | 250 | ~2 trading days |
| **5m** | `seq_5m` | 225 | ~3 trading days |
| **15m** | `seq_15m` | 200 | ~8 trading days |
| **45m** | `seq_45m` | 160 | ~20 trading days (~1 month) |
| **1h** | `seq_1h` | 180 | ~30 trading days (~1.5 months) |
| **1d** | `seq_1d` | 120 | ~120 trading days (~6 months) |

---

## 4. Production Output Parquet Schema

Written to `branch_c_predictions.parquet`:

| Column | Type | Description |
| :--- | :--- | :--- |
| `company_id` | `int64` / `string` | Stock symbol / company ID |
| `prediction_timestamp` | `string` | ISO timestamp of forecast point |
| `predicted_return_5d` | `float32` | Continuous predicted 5-day forward return |
| `predicted_direction` | `string` | Categorical signal: `UP`, `DOWN`, `NO_TRADE` |
| `memory_similarity_score` | `float32` | Max cosine similarity (regime confidence) |
| `model_version` | `string` | Experiment name (e.g., `tlstm_prod_v1`) |
| `model_checksum` | `string` | SHA256 checksum of loaded `model.ckpt` |
| `feature_version` | `string` | `v1.0` |
