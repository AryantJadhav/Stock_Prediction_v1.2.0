# Branch B — Production Inference & Main Assembler Integration Final Report

> **Status:** `PHASE 1–10 COMPLETE` | `MODEL FROZEN & IMMUTABLE` | **CLASSIFICATION A: PRODUCTION INFERENCE READY**  
> **Production Parquet Path:** `/home/Aryant050/Stock_Predictor/branch-b/production/predictions/2026-08-04/branch_b_predictions.parquet`  
> **Production Metadata JSON:** `/home/Aryant050/Stock_Predictor/branch-b/production/predictions/2026-08-04/branch_b_metadata.json`  
> **Production Validation JSON:** `/home/Aryant050/Stock_Predictor/branch-b/production/predictions/2026-08-04/branch_b_data_validation.json`

---

## 1. System & Model Provenance Identifiers

| Metric / Parameter | Value / Identifier |
| :--- | :--- |
| **Model Identity Version** | `518-relative-v1` |
| **Feature Version** | `v1.2.0` |
| **Docker Image Tag** | `aryant050/branch-b:518-relative-v1` |
| **Docker Image Digest** | `sha256:2622f919a9f638818ff1f0c3893acd063518c97b39d87e3b792ee0fb5a8582bc` |
| **Checkpoint Path** | `/home/Aryant050/Stock_Predictor/branch-b/artifacts_518_relative_return/model_518_relative.ckpt` |
| **Checkpoint SHA256 Checksum** | `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10` |
| **Dataset Path** | `/home/Aryant050/Stock_Predictor/branch-b/data/full_daily_corpus.parquet` |
| **Dataset SHA256 Checksum** | `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c` |
| **GPU Server Hardware** | NVIDIA GeForce RTX 4090 (24 GB VRAM, Driver 580.173, CUDA 13.0) |

---

## 2. Production Inference Execution Summary

- **Inference Module:** `branch_b.predict` (`d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\branch_b\predict.py`)
- **Inference Execution Timestamp:** `2026-08-19T17:12:47.532819+00:00`
- **Total Input Raw Rows:** `679,676` rows (`2020-01-06` to `2026-08-04`)
- **Total Input Companies:** `529` raw companies
- **Eligible Stock Universe:** **`518` companies** (passed $\ge 100$ trading days minimum history gate)
- **Excluded Stock Universe:** `11` companies (insufficient historical depth)
- **Inference Window Samples:** `562,379` time series windows
- **Total Production Output Rows:** **`2,249,516` rows** ($562,379 \text{ windows} \times 4 \text{ horizons}$)
- **Missing Predictions Count:** **`0` missing predictions** across the eligible universe
- **Total Runtime:** `572.6` seconds ($\sim 9.5$ minutes full end-to-end forward pass + date-isolated ranking + Parquet writing)

---

## 3. Data & Quantile Validation Audits

### **A. Pre-Inference Data Validation Report (`branch_b_data_validation.json`)**
- **Status:** **`PASSED`**
- **Required Columns Audit:** All required columns (`company_id`, `date`, `open`, `high`, `low`, `close`, `volume`) present and non-null.
- **Price Validity Audit:** 0 non-positive prices (`close > 0`), 0 inverted high/low envelopes (`high >= low`).
- **Duplicate Audit:** 0 duplicate `(company_id, date)` pairs.
- **Issues Found:** `0` critical issues.
- **Warnings:** 11 companies excluded for $<100$ days history.

### **B. Post-Inference Quantile Validation Report (`branch_b_metadata.json`)**
- **Total Evaluated Points:** `5,623,790` quantile predictions ($562,379 \text{ windows} \times 10 \text{ steps}$)
- **NaN Count:** **`0`**
- **Inf Count:** **`0`**
- **Quantile Crossing Count:** `5,446` points ($q_{k+1} < q_k$) out of $22,495,160$ cumulative quantile comparisons
- **Quantile Crossing Rate:** **`0.0242%`** ($< 0.025\%$)
- **Validation Status:** **`VALID (PASS)`**

---

## 4. Production Output Schema & Format Contract

The canonical Branch B output is written to `/app/production/predictions/YYYY-MM-DD/branch_b_predictions.parquet` with the following 19 columns:

| Column Name | Data Type | Description |
| :--- | :---: | :--- |
| `company_id` | `string` | Ticker / Company ID (e.g. `RELIANCE`, `HDFCBANK`) |
| `prediction_timestamp` | `datetime64[ns]` | Forecast origin date |
| `model_version` | `string` | Immutable version tag (`518-relative-v1`) |
| `horizon` | `string` | Forecast horizon (`h1`, `h2`, `h5`, `h10`) |
| `relative_return_q10` | `float64` | 10th percentile predicted cumulative relative return |
| `relative_return_q25` | `float64` | 25th percentile predicted cumulative relative return |
| `relative_return_q50` | `float64` | 50th percentile (median) predicted cumulative relative return |
| `relative_return_q75` | `float64` | 75th percentile predicted cumulative relative return |
| `relative_return_q90` | `float64` | 90th percentile predicted cumulative relative return |
| `uncertainty_iqr` | `float64` | Interquartile range uncertainty ($q_{90} - q_{10}$) |
| `cross_sectional_rank` | `int64` | **1 (highest predicted q50 relative return) to $N_t$** |
| `cross_sectional_percentile` | `float64` | **0.0 to 1.0 (1.0 = top ranked stock for date & horizon)** |
| `sector` | `string` | Sector classification |
| `liquidity_tercile` | `string` | Liquidity tier (`high`, `mid`, `low`) |
| `market_regime` | `string` | Regime label at forecast origin (`weak_bull`, `high_volatility`, etc.) |
| `model_checksum` | `string` | `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10` |
| `dataset_checksum` | `string` | `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c` |
| `inference_timestamp` | `string` | ISO timestamp of inference execution |
| `feature_version` | `string` | Feature engineering schema version (`v1.2.0`) |

---

## 5. Main Assembler Integration Contract (Section 17–18)

### **Primary Contribution of Branch B:**
- **Primary Signal:** Cross-Sectional Relative-Return Ranking (`cross_sectional_percentile` & `cross_sectional_rank`) for forecast horizon $h10$.
- **Secondary Signal:** Point relative return forecast (`relative_return_q50`), tail uncertainty (`uncertainty_iqr`), and market regime context (`market_regime`).

### **Assembler Status:**
- The Main Assembler codebase is **not yet present** in the repository.
- **Section 18 Strict Mandate Enforced:** We have **NOT** invented arbitrary branch weights, portfolio weights, buy/sell thresholds, risk limits, or trading rules.

---

## 6. Execution Command for Production Inference

```bash
docker run --gpus all --rm \
  -e PYTHONPATH=/app \
  -v "/path/to/branch-b:/app" \
  aryant050/branch-b:518-relative-v1 \
  python /app/branch_b/predict.py \
    --model /app/artifacts_518_relative_return/model_518_relative.ckpt \
    --data /app/data/full_daily_corpus.parquet \
    --output /app/production/predictions/2026-08-04/branch_b_predictions.parquet
```

---

## 7. Remaining Blockers & Next Steps

1. **Main Assembler Code:** The Main Assembler implementation (for fusing Branch A, B, C, D, E signals) needs to be committed to the repository for Phase 11 (Assembler Integration) and Phase 12 (End-to-End Validation).
2. **Shadow Pipeline Ready:** Branch B production outputs are 100% standardized, validated, and ready to feed into the Assembler shadow/paper-trading pipeline immediately upon submission of the Assembler code.
