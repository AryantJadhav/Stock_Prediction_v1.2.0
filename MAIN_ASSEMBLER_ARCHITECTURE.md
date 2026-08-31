# Stock Prediction System — Main Assembler Architecture & Audit Report

> **Official Technical Report Reference:** `Branch_A_to_E_Technical_Report.docx` (Date: 5 August 2026)  
> **Status:** `PHASE 1 SOURCE SPECIFICATION & AUDIT COMPLETE` | `READY FOR IMPLEMENTATION`

---

## 1. Main Assembler Architecture (Extracted from Technical Report)

The Stock Prediction System uses a multi-branch design where heterogeneous branch models process market data across different temporal and structural perspectives, feeding into a unified **Decision Layer & Risk Controller**:

```
                  Market & Alternative Data Inputs
                                 │
     ┌───────────────────────────┼───────────────────────────┐
     │                           │                           │
     ▼                           ▼                           ▼
 Branch A                    Branch B                    Branch E
Tactical Direction           Strategic Ranking           News Sentiment
(GAF-CNN 15-min)             (518 TFT 10-day)            (FinBERT)
[UP/DOWN/NO_TRADE]           [q10..q90, Percentile]       [Sentiment & Risk]
     │                           │                           │
     └───────────────────────────┼───────────────────────────┘
                                 │
                                 ▼
                     Multi-Branch Feature Matrix
                                 │
                                 ▼
                     Genetic Feature Selection
                     (GA on TRAIN split only)
                                 │
                                 ▼
                      XGBoost Decision Layer
                     (Fit on TRAIN, tuned on VAL)
                                 │
                                 ▼
                     Composite Decision Score
                                 │
                                 ▼
                    Fuzzy Logic Risk Controller
           (Composite score + Uncertainty + Volatility)
                                 │
                                 ▼
                     Dynamic Risk / Lot-Size Allocation
                                 │
                                 ▼
                        Final System Output
```

---

## 2. Status Audit of All System Branches

| Branch | Identity & Core Model | Prediction Objective | Output Schema | Current Status in Repository |
| :--- | :--- | :--- | :--- | :---: |
| **Branch A** | Tactical GAF-CNN | 15-min price direction | Probabilities `p_up`, `p_down`, `p_no_trade` | **`IMPLEMENTED & TRAINED`** (`branch-a/`) |
| **Branch B** | Strategic TFT | 10-day relative return & stock selection | Quantiles $q_{10}..q_{90}$, `cross_sectional_percentile` | **`FROZEN / PRODUCTION READY`** (`branch-b/`) |
| **Branch C** | Memory Transductive LSTM | Historical state re-weighting | Similarity-weighted memory signal | `[NOT IMPLEMENTED / PAPER SPEC ONLY]` |
| **Branch D** | Relational GCN / SM2PNet | Cross-stock graph context | Graph structural representation | `[NOT IMPLEMENTED / PAPER SPEC ONLY]` |
| **Branch E** | News FinBERT + PPO | News sentiment & event risk | Sentiment score & risk flags | **`IN-PROGRESS`** (`branch-e/`) |

---

## 3. Available vs To-Be-Implemented Components

### **Components Available in Repository:**
1. **Branch B Production Engine:** `branch_b.predict` producing `branch_b_predictions.parquet` (`518-relative-v1`, SHA256: `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10`).
2. **Branch A Tactical Pipeline:** `app.phase1_predict` producing short-term GAF-CNN probabilities.
3. **Branch E Sentiment Module:** `branch_e.finbert_sentiment` producing sentiment scores.

### **Components To Be Implemented (Main Assembler Package):**
1. **Multi-Branch Feature Matrix Aligner:** Combines Branch A, B, and E predictions on `(company_id, prediction_timestamp, horizon)` without lookahead.
2. **Genetic Algorithm Feature Selector:** Performs evolutionary feature selection on the training split.
3. **XGBoost Decision Layer:** Fits non-linear decision tree ensemble to map branch features to composite trade confidence.
4. **Fuzzy Logic Risk Controller:** Translates composite confidence, Branch B tail uncertainty ($IQR$), and volatility into dynamic position lot sizes.
5. **End-to-End Test & Historical Pipeline:** Automated test suite and historical shadow evaluation runner.

---

## 4. Multi-Branch Feature Matrix Schema

For every `(company_id, prediction_timestamp, horizon)` row, the multi-branch feature matrix incorporates:

- **Branch B Signals:** `b_cross_sectional_percentile`, `b_cross_sectional_rank`, `b_relative_return_q50`, `b_relative_return_q10`, `b_relative_return_q90`, `b_uncertainty_iqr`, `b_market_regime`, `b_liquidity_tercile`, `b_sector`.
- **Branch A Signals:** `a_prob_up`, `a_prob_down`, `a_prob_no_trade`, `a_predicted_direction`.
- **Branch E Signals:** `e_sentiment_score`, `e_event_risk_flag`.
- **Provenance Fields:** `company_id`, `prediction_timestamp`, `horizon`, `model_version_b`, `model_checksum_b`, `dataset_checksum_b`.

---

## 5. Genetic Algorithm (GA) Workflow

- **Input:** Full multi-branch feature matrix on `TRAIN` split (`2020-01-06` to `2024-06-30`).
- **Chromosome:** Binary vector $c \in \{0, 1\}^D$ indicating feature inclusion.
- **Fitness Function:** Cross-validated rank correlation or classification AUC on `TRAIN` split.
- **Evolutionary Process:** Selection, single-point crossover, bit-flip mutation over $G$ generations.
- **Strict Rule:** GA operates **strictly on TRAIN data**. `VALIDATION` and `TEST` splits are 100% untouched during feature selection.

---

## 6. XGBoost Decision Layer & Fuzzy Logic Risk Controller

### **XGBoost Decision Layer:**
- Fits XGBoost model on selected features from GA to produce `composite_confidence` score $S \in [0.0, 1.0]$.
- Fit on `TRAIN` split, early-stopping tuned on `VALIDATION` split.

### **Fuzzy Logic Risk Controller:**
- Combines `composite_confidence`, `uncertainty_iqr`, and `market_volatility` into dynamic position lot sizes $L \in [0.0, 1.0]$.
- **Rules:**
  - `(HIGH confidence AND LOW uncertainty AND HIGH liquidity) -> FULL lot size (1.0)`
  - `(LOW confidence OR HIGH uncertainty) -> REDUCED / ZERO lot size (0.0)`
- Membership boundaries are configurable parameters, tuned strictly on `TRAIN/VAL` data.

---

## 7. Proposed Assembler Directory & File Structure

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

---

## 8. Files Intentionally Untouched

- `branch-b/artifacts_518_relative_return/model_518_relative.ckpt` (Frozen, SHA256: `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10`)
- `branch-b/data/full_daily_corpus.parquet` (Frozen, SHA256: `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c`)
- `branch-b/branch_b/predict.py` (Frozen production inference engine)
- `branch-b/production/predictions/2026-08-04/branch_b_predictions.parquet` (Frozen production output)
- All historical research artifacts (`artifacts/`, `artifacts_250/`, `artifacts_250_return_target/`, `artifacts_250_relative_target/`)
