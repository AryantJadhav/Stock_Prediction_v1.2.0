# Main Assembler Implementation Readiness Report

> **Official Technical Report Reference:** `Branch_A_to_E_Technical_Report.docx` (Date: 5 August 2026)  
> **Status:** `PHASE 1–6 AUDIT COMPLETE` | `READY FOR ASSEMBLER PACKAGE IMPLEMENTATION`

---

## 1. Branch Status & Data Availability Audit

| Branch | Identity & Core Model | Prediction Objective | Output Schema | Historical Dataset Status (2020–2026) | Included in Current Assembler? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Branch A** | Tactical GAF-CNN | 15-min price direction | Probabilities (`p_up`, `p_down`, `p_no_trade`) | **Available** in `branch-a/` | **YES** |
| **Branch B** | Strategic TFT | 10-day relative return & stock selection | Quantiles $q_{10}..q_{90}$, `cross_sectional_percentile` | **Available & Frozen** (`518-relative-v1`) | **YES (Primary Signal)** |
| **Branch C** | Transductive LSTM Memory | Historical state re-weighting | Similarity memory signal | **Unavailable** (Paper Synopsis Only) | **EXCLUDED (Reported)** |
| **Branch D** | Graph Convolutional Network | Cross-stock relational graph | Graph representation | **Unavailable** (Paper Synopsis Only) | **EXCLUDED (Reported)** |
| **Branch E** | News FinBERT + PPO | News sentiment & event risk | Sentiment score & risk flags | **Code Present / Historical News CSV Missing** | **EXCLUDED (Reported)** |

### **Explicit Branch Availability Statement:**
```
Branches C and D are unavailable (specified in paper synopsis only; no code or checkpoints exist).
Branch E code exists, but historical news sentiment CSV files for 2020-2026 do not exist in the repository.
Per strict system rules, Branch C, D, and E outputs are NOT fabricated.
Initial Production Assembler Fusion: Branch A (Tactical) + Branch B (Strategic).
The architecture remains fully extensible to accept Branch E, C, and D as they become available.
```

---

## 2. Main Assembler Target Definition & Leakage Controls

### **Target Definition `[IMPLEMENTATION-REQUIRED]`:**
- **Target Variable ($y_{i,t}$):** `1` if forward 10-day relative return $r_{i,t+10} - \bar{r}_{t+10} > 0$ (outperforming the cross-sectional market mean), `0` otherwise.
- **Target Horizon:** **10-day forward horizon (`h10`)**, matching Branch B's primary strategic forecast length.
- **Leakage Controls:**  
  - Target $y_{i,t}$ is constructed strictly using future 10-day returns ($t+1$ to $t+10$).
  - All input features from Branch A and Branch B use data available strictly at or before forecast origin timestamp $t$.

---

## 3. Multi-Branch Feature Matrix Schema (`A + B`)

For every `(company_id, prediction_timestamp, horizon)` row:

| Feature Name | Source Branch | Data Type | Description |
| :--- | :---: | :---: | :--- |
| `b_cross_sectional_percentile` | Branch B | `float64` | Primary stock selection signal ($0.0 - 1.0$) |
| `b_cross_sectional_rank` | Branch B | `int64` | Cross-sectional rank ($1 - N_t$) |
| `b_relative_return_q50` | Branch B | `float64` | Median point forecast of 10-day relative return |
| `b_relative_return_q10` | Branch B | `float64` | 10th percentile predicted relative return |
| `b_relative_return_q90` | Branch B | `float64` | 90th percentile predicted relative return |
| `b_uncertainty_iqr` | Branch B | `float64` | Interquartile range uncertainty ($q_{90} - q_{10}$) |
| `b_market_regime` | Branch B | `categorical` | Regime label (`weak_bull`, `high_volatility`, etc.) |
| `b_liquidity_tercile` | Branch B | `categorical` | Liquidity tier (`high`, `mid`, `low`) |
| `b_sector` | Branch B | `categorical` | Sector classification |
| `a_prob_up` | Branch A | `float64` | GAF-CNN probability of UP move |
| `a_prob_down` | Branch A | `float64` | GAF-CNN probability of DOWN move |
| `a_prob_no_trade` | Branch A | `float64` | GAF-CNN probability of NO_TRADE |
| `a_predicted_direction` | Branch A | `int64` | Predicted class (`1`, `-1`, `0`) |

---

## 4. Train / Validation / Test Temporal Split

To guarantee zero lookahead or data contamination across feature selection, model tuning, and evaluation:

1. **TRAIN Split (`2020-01-06` to `2024-06-30`):**  
   - 3.5 years ($\sim 364,000$ windows across 518 stocks).  
   - Used **exclusively** for Genetic Algorithm (GA) feature selection and XGBoost decision tree training.
2. **VALIDATION Split (`2024-07-01` to `2025-05-18`):**  
   - 11 months ($\sim 59,000$ windows across 518 stocks).  
   - Used for XGBoost early stopping and Fuzzy Logic Risk Controller hyperparameter validation.
3. **UNTOUCHED TEST Split (`2025-05-19` to `2026-08-04`):**  
   - 1.2 years ($57,977$ windows across 518 stocks).  
   - **Zero feedback to GA, XGBoost, or Fuzzy Controller.** Used strictly for one-shot out-of-sample ablation evaluation.

---

## 5. Genetic Algorithm, XGBoost, & Fuzzy Logic Methodology

### **A. Genetic Algorithm Feature Selection:**
- Operates **strictly on TRAIN data**.
- Chromosome: Binary inclusion vector $c \in \{0, 1\}^D$.
- Fitness Function: Cross-validated rank IC or AUC on `TRAIN` split.
- Output: `selected_features.json` (reproducible with random seed `42`).

### **B. XGBoost Decision Layer:**
- Fit on selected GA features using `TRAIN` split.
- Early stopping tuned on `VALIDATION` split (`eval_metric="auc"` or `"logloss"`).
- Output: `assembler_model.json` / binary model checkpoint.

### **C. Fuzzy Logic Risk Controller:**
- Input: `composite_confidence` (XGBoost score $S \in [0.0, 1.0]$), `b_uncertainty_iqr`, `market_volatility`.
- Output: Dynamic Lot-Size Scaling Factor $L \in [0.0, 1.0]$.
- Rules & Membership Boundaries: Configurable dataclass parameters (`FuzzyRiskConfig`), evaluated strictly on `TRAIN/VAL` data.

---

## 6. Proposed Package Structure (`assembler/`)

```
d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\assembler\
├── __init__.py               # Package exports
├── config.py                 # Dataclasses for Assembler, GA, XGBoost, & Fuzzy Controller
├── schemas.py                # Schema validation for inputs & outputs
├── loaders.py                # Prediction loaders for Branch A, B, & E
├── aligner.py                # Leak-free timestamp, company, & horizon aligner
├── ga_selection.py           # Genetic Algorithm feature selection
├── xgboost_layer.py          # XGBoost decision layer model
├── fuzzy_risk.py             # Fuzzy Logic Risk Controller
├── pipeline.py               # End-to-end training & historical evaluation runner
├── cli.py                    # Production CLI interface
└── tests/                    # Unit & integration test suite
    ├── test_aligner.py
    ├── test_ga.py
    ├── test_xgboost.py
    └── test_fuzzy.py
```
