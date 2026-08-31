# Main Assembler Source Specification

> **Source Documents Inspected:**
> 1. `Branch_A_to_E_Technical_Report.docx` (Date: 5 August 2026)
> 2. `Branch_A_B_Technical_Report.docx` (Date: 5 August 2026)
> 3. `Branch_A_to_E_Technical_Report.pdf`
> 
> **Status:** `PHASE 1 SOURCE SPECIFICATION COMPLETE` | `WAITING FOR USER FEEDBACK BEFORE IMPLEMENTATION`

---

## 1. System Architecture & Branch Responsibilities

According to the official project technical report (`Branch_A_to_E_Technical_Report.docx`), the Stock Prediction System is a multi-branch architecture designed to fuse tactical, strategic, historical, relational, and sentiment signals into a risk-adjusted decision matrix.

### **Branch Overview Matrix:**

| Branch | Primary Purpose | Core Model / Technique | Output Format / Schema | Status in Repo |
| :--- | :--- | :--- | :--- | :---: |
| **Branch A** | Short-term tactical direction | GAF-CNN (GASF/GADF 2-channel 60x60 images) | Direction probabilities (`UP`, `DOWN`, `NO_TRADE`) | **`EXISTS`** (`branch-a/`) |
| **Branch B** | Strategic multi-horizon forecasting & stock selection | Temporal Fusion Transformer (TFT) | Quantiles ($q_{10}, q_{25}, q_{50}, q_{75}, q_{90}$), relative return, cross-sectional ranks & percentiles | **`FROZEN / PRODUCTION READY`** (`branch-b/`) |
| **Branch C** | Historical memory & regime retrieval | Transductive LSTM (TLSTM) re-weighting | Memory-informed signal / hidden state similarity | `[PAPER-SPECIFIED ONLY / NOT IN REPO]` |
| **Branch D** | Cross-stock relational structure | Graph Convolutional Network (GCN / SM2PNet) | Relation-aware cross-stock representation | `[PAPER-SPECIFIED ONLY / NOT IN REPO]` |
| **Branch E** | News sentiment & event risk | FinBERT + PPO refinement | Sentiment & event risk scores | **`IN-PROGRESS`** (`branch-e/`) |
| **Main Assembler** | Multi-branch signal fusion & portfolio decision | XGBoost Assembler + Fuzzy Logic Risk Controller | Final weighted decision matrix & risk-adjusted position lot sizes | **`NOT FOUND IN REPO (TO BE BUILT)`** |

---

## 2. Source-by-Source Tagged Requirements

### **A. Architecture & Decision Layer**
- `[PAPER-SPECIFIED]` The five branch outputs feed into a common decision layer designed to translate multi-horizon predictions into a risk-adjusted decision matrix rather than relying on any single model branch.
- `[PAPER-SPECIFIED]` **XGBoost Assembler:** Combines branch outputs into a final weighted decision matrix.
- `[PAPER-SPECIFIED]` **Fuzzy Logic Controller:** Converts composite confidence and market conditions (e.g. bid-ask spread, volatility) into a dynamic lot-size or risk-allocation decision.
- `[PAPER-SPECIFIED]` **Implementation Note in Paper:** *"Branches C, D, and E are documented in the supplied synopsis as the intended architecture... Their inclusion in this report distinguishes proposed functionality from the currently inspected Branch A and Branch B implementations."*
- `[REPOSITORY-SPECIFIED]` Branch B is frozen as `518-relative-v1` (`model_518_relative.ckpt`, SHA256: `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10`) producing daily `branch_b_predictions.parquet`.
- `[NOT SPECIFIED IN SOURCE]` Hard-coded XGBoost feature weights across branches (must be trained/configurable, not invented).
- `[NOT SPECIFIED IN SOURCE]` Fixed directional thresholds (e.g. `percentile > 0.8 = BUY`).

---

## 3. Branch B Production Output Contract

Branch B contributes strategic stock-selection skill to the Main Assembler. Its output is frozen and stored at `/app/production/predictions/YYYY-MM-DD/branch_b_predictions.parquet`:

```
company_id                  : object         (e.g. RELIANCE, HDFCBANK)
prediction_timestamp        : datetime64[ns] (Forecast origin date)
model_version               : object         ("518-relative-v1")
horizon                     : object         ("h1", "h2", "h5", "h10")
relative_return_q10         : float64        (10th percentile predicted relative return)
relative_return_q25         : float64        (25th percentile predicted relative return)
relative_return_q50         : float64        (50th percentile / median relative return)
relative_return_q75         : float64        (75th percentile predicted relative return)
relative_return_q90         : float64        (90th percentile predicted relative return)
uncertainty_iqr             : float64        (q90 - q10 uncertainty width)
cross_sectional_rank        : int64          (1 = highest predicted q50 relative return to N_t)
cross_sectional_percentile  : float64        (0.0 to 1.0, 1.0 = top ranked stock for date & horizon)
sector                      : object         (Sector classification)
liquidity_tercile           : object         ("high", "mid", "low")
market_regime               : object         ("weak_bull", "high_volatility", etc.)
model_checksum              : object         ("313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10")
dataset_checksum            : object         ("c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c")
inference_timestamp         : object         (ISO timestamp)
feature_version             : object         ("v1.2.0")
```

### **Assembler Signals Consumed from Branch B:**
- **Primary Signal:** `h10` `cross_sectional_percentile`
- **Secondary Signals:** `h10` `relative_return_q50`, `uncertainty_iqr`, `market_regime`, `liquidity_tercile`

---

## 4. Proposed Main Assembler Architecture & File Structure

To implement the paper-specified Main Assembler without touching any frozen Branch B code, we propose building an independent, modular `assembler` package inside `d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\assembler`:

```
d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\assembler\
├── __init__.py               # Package initialization
├── config.py                 # Assembler & model configuration schemas
├── schemas.py                # Data validation schemas (Pydantic / dataclasses)
├── loaders.py                # Branch prediction loaders (Branch A, B, E)
├── aligner.py                # Cross-branch date, stock, and horizon alignment
├── fusion.py                 # XGBoost Assembler fusion & signal matrix builder
├── risk.py                   # Fuzzy Logic risk controller & position sizing interface
├── validation.py             # Pre-fusion & post-fusion assertion test suite
├── cli.py                    # Production CLI interface
└── tests/                    # Unit & integration test suite
    ├── test_aligner.py
    ├── test_fusion.py
    └── test_schemas.py
```

---

## 5. Execution & Integration Workflow Plan

1. **Step 1:** Create `assembler/` package with strict input schema validation for Branch A, B, and E.
2. **Step 2:** Implement `aligner.py` to join Branch B predictions with Branch A tactical signals and Branch E sentiment scores on `(company_id, prediction_timestamp)`.
3. **Step 3:** Implement `fusion.py` to construct the multi-branch feature matrix for the XGBoost decision layer.
4. **Step 4:** Implement `risk.py` for Fuzzy Logic risk-adjusted lot sizing.
5. **Step 5:** Write comprehensive integration tests (`assembler/tests/`) covering data alignment, missing prediction handling, quantile monotonicity, and rank range checks.
6. **Step 6:** Run historical paper/shadow validation pipeline on the remote RTX 4090 GPU server.
