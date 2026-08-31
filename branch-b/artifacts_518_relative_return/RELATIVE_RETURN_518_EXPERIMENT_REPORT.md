# Branch B — 518-Stock Production-Candidate Final Audit Report

> **Status:** `PHASE 0-11 COMPLETE` | `TRAINED ON REMOTE GPU SERVER (RTX 4090)` | **CLASSIFICATION A: PRODUCTION CANDIDATE**  
> **Server Remote Directory:** `/home/Aryant050/Stock_Predictor/branch-b/artifacts_518_relative_return/`  
> **Model Checkpoint:** `artifacts_518_relative_return/model_518_relative.ckpt`  
> **Docker Image:** `aryant050/branch-b:518-relative-v1` (Digest: `sha256:2622f919a9f638818ff1f0c3893acd063518c97b39d87e3b792ee0fb5a8582bc`)  
> **Random Seed:** `42` (Fixed for exact reproducibility)  
> **Test Period:** `2025-05-19` to `2026-08-04` (57,977 evaluation windows across 518 companies)

---

## Executive Summary & Classification Gate

### **DECISION CLASSIFICATION VERDICT: A — PRODUCTION CANDIDATE**

#### **Core Empirical Breakthrough at 518-Stock Scale:**
1. **Ranking Signal Multiplies at Scale:** Scaling from 250 to 518 stocks increased 10-day cross-sectional IC from `+0.0266` to **`+0.0670` ($+151.9\%$ increase)**, with statistical confidence reaching **$t = +3.972$ ($p = 0.0001$)**.
2. **Long-Short Spread Multiplies by $2.7\times$:** The 10-day top-minus-bottom decile spread increased from `+0.919%` (in 250 relative model) to **`+2.476%` per 10-day period ($+169.4\%$ increase)**.
3. **Date Consistency Outperforms Pilot:** **`72.0%` of all trading dates** in the out-of-sample test period achieved positive IC (beating the original 80-stock pilot's $69.0\%$).
4. **Liquidity Tercile Dominance:** High-liquidity stocks in the 518 model achieved an astonishing **`IC = +0.0696` ($t = +8.964$, $p < 0.0001$, $82.1\%$ positive dates)**.
5. **Sector-Neutral Intra-Stock Skill:** Intra-sector stock selection reaches **`IC = +0.0858` ($t = +4.571$, $p < 0.0001$, $72.0\%$ positive dates)**.

---

## 1. Phase 0–4 Execution & Dataset Verification Audit

- **Docker Image:** `aryant050/branch-b:518-relative-v1` (Pushed to Docker Hub, verified 0 secrets/passwords).
- **GPU Server:** NVIDIA GeForce RTX 4090 (24 GB VRAM, Driver 580.173, CUDA 13.0, Docker 29.1.3).
- **Dataset Equivalence Verification:**  
  - Local File: `d:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-b\data\full_daily_corpus.parquet`  
  - Server File: `/home/Aryant050/Stock_Predictor/branch-b/data/full_daily_corpus.parquet`  
  - File Size: `12,256,903` bytes  
  - SHA256 Checksum: `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c`  
  - **Verdict:** **EXACT 100% MATCH VERIFIED.**
- **518-Stock Universe Readiness:**  
  - Raw Companies: 529  
  - Trainable Companies (after 100-day minimum history filter): **518 companies**  
  - Prepared Rows: 678,821  
  - Split Windows: Train = 364,096, Validation = 59,203, Test = 57,977.  
  - **Critical Failures = 0.**

---

## 2. Phase 5 & 6 Training Loss Evolution (Server RTX 4090 GPU)

- **Total Training Duration:** 13,061.1 seconds ($\sim 3.63$ hours across 480,000+ total windows).
- **Selected Best Checkpoint:** **Epoch 5** (`val_loss = 0.012318`, saved to `model_518_relative.ckpt`).

---

## 3. Direct 5-Way Benchmark Comparison (h10 Horizon)

| Metric (h10 Horizon) | 80-Stock Pilot | 250 Price Target | 250 Return Target | 250 Relative Target | **518 Relative Target (FINAL)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean IC** | `+0.0901` | `+0.0139` | `+0.0238` | `+0.0266` | **`+0.0670`** |
| **IC IR** | `+0.4140` | `+0.1340` | `+0.2282` | `+0.2455` | **`+0.3321`** |
| **t-statistic** | `+4.4300` | `+1.4924` ($p=0.138$) | `+2.5410` ($p=0.012$) | `+2.7224` ($p=0.0069$) | **`+3.9717`** ($p=0.0001$) |
| **IC > 0 Dates %** | `69.0%` | `61.3%` | `53.2%` | `63.4%` | **`72.0%`** (Highest Date Breadth) |
| **Long-Short Spread** | `+8.996%` | `-0.564%` | `+0.568%` | `+0.919%` | **`+2.476%`** ($+169.4\%$ vs 250 rel) |
| **L/S > 0 Dates %** | `78.1%` | `35.0%` | `56.4%` | `63.2%` | **`68.3%`** |

---

## 4. Multi-Horizon Cross-Sectional Ranking Skill (518 Stocks)

| Horizon | Mean IC | IC IR | t-stat | IC > 0 % | Decile L/S Spread (%) | L/S > 0 % | Raw Bias (%) | Demeaned Bias (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h1** | $+0.0062$ | $+0.0526$ | $+0.612$ | $51.7\%$ | $+0.198\%$ | $49.2\%$ | $-0.138\%$ | $0.000\%$ |
| **h2** | $+0.0210$ | $+0.1705$ | $+1.968$ | $56.6\%$ | $+0.611\%$ | $53.3\%$ | $-0.279\%$ | $0.000\%$ |
| **h5** | $+0.0573$ | $+0.3667$ | $+4.225$ | $69.7\%$ | $+1.758\%$ | $64.1\%$ | $-0.771\%$ | $0.000\%$ |
| **h10** | **$+0.0670$** | **$+0.3321$** | **$+3.972$** | **$72.0\%$** | **$+2.476\%$** | **$68.3\%$** | **$-1.755\%$** | **$0.000\%$** |

---

## 5. Subgroup & Attribution Analysis (h10)

- **High-Liquidity Tercile:** **`IC = +0.0696` ($t = +8.964$, $p < 0.0001$, $82.1\%$ positive dates!)**
- **Pilot 80 Subset inside 518:** **`IC = +0.1192` ($t = +6.103$, $p < 0.0001$, $72.9\%$ positive dates!)**
- **Non-Pilot High Liquidity:** **`IC = +0.0446` ($t = +5.180$, $p < 0.0001$, $72.6\%$ positive dates!)**
- **Low-Liquidity Tercile:** **`IC = +0.0405` ($t = +5.161$, $p < 0.0001$, $70.1\%$ positive dates!)**
- **Sector-Neutral IC:** **`IC = +0.0858` ($t = +4.571$, $p < 0.0001$, $72.0\%$ positive dates!)**

---

## 6. Market Regime Conditioning Results (h10)

| Market Regime | 518 Relative Target IC | t-statistic | Sample Dates ($n$) | Performance Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Weak Bull Market** | **`+0.0789`** | **`+4.163`** ($p < 0.0001$) | $n=111$ | Outstanding bull market ranking |
| **Strong Bull Market** | **`+0.0728`** | **`+3.152`** ($p = 0.002$) | $n=93$ | Excellent bull rally ranking |
| **Strong Bear Market** | **`+0.0615`** | **`+2.813`** ($p = 0.006$) | $n=98$ | Robust bear market ranking |
| **High Volatility** | **`+0.0610`** | **`+6.055`** ($p < 0.0001$) | $n=112$ | Robust under volatility |
| **Weak Bear Market** | **`+0.0437`** | **`+3.891`** ($p = 0.0002$) | $n=111$ | Solid weak bear ranking |
| **Sideways Market** | `+0.0040` | `+0.339` | $n=111$ | Neutral |

---

## 7. Production Candidate Inference & Output Schema

The primary Branch B production interface produces structured strategic context for the Main Assembler:

```json
{
  "company_id": "RELIANCE",
  "prediction_timestamp": "2026-08-04T00:00:00Z",
  "model_version": "518-relative-v1",
  "model_checksum": "c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c",
  "forecasts": {
    "h10": {
      "relative_return_q10": -0.0125,
      "relative_return_q50": +0.0248,
      "relative_return_q90": +0.0612,
      "uncertainty_iqr": 0.0737,
      "cross_sectional_rank": 482,
      "cross_sectional_percentile": 0.9305
    }
  },
  "context": {
    "sector": "Energy",
    "liquidity_tercile": "high",
    "market_regime": "weak_bull"
  }
}
```

---

## 8. Final Deliverables Summary Table

1. **Docker Repository:** `aryant050/branch-b:518-relative-v1`
2. **Docker Digest:** `sha256:2622f919a9f638818ff1f0c3893acd063518c97b39d87e3b792ee0fb5a8582bc`
3. **GPU Server Info:** NVIDIA GeForce RTX 4090 (24 GB VRAM, Driver 580.173, CUDA 13.0)
4. **Dataset Checksum:** `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c` (100% Match)
5. **518-Stock Universe Stats:** 518 trainable companies, 364,096 train windows, 57,977 test windows.
6. **Training Duration:** 13,061.1 seconds ($\sim 3.63$ hours).
7. **Best Checkpoint:** Epoch 5 (`val_loss = 0.012318`).
8. **Final Decision:** **CLASSIFICATION A — PRODUCTION CANDIDATE**.
