# Branch B — 250-Stock Comprehensive Evaluation & Scaling Diagnosis

> **Status:** `TRAINED` | `VALIDATED` | **NOT PRODUCTION-READY**  
> **Evaluation Checkpoint:** `branch-b/artifacts_250/model_250.ckpt`  
> **Test Period:** `2025-05-19` to `2026-08-04` (27,932 evaluation windows across 250 companies)

---

## Executive Summary & Classification

Based on rigorous out-of-sample evaluation on the untouched 2025–2026 test set, the 250-stock Branch B experiment is classified as:

### **CLASSIFICATION: B — Promising, but requires controlled investigation**

#### **Key Empirical Findings:**
1. **High-Liquidity Signal Preservation & Expansion:** While full-universe 10-day cross-sectional IC drops to `+0.0139` (t-stat `+1.492`), **in the high-liquidity stock tercile (top 1/3 by volume), the cross-sectional ranking signal is exceptionally strong:**
   - **h10 High-Liquidity IC:** `+0.0820`
   - **h10 High-Liquidity IC IR:** `+0.7075`
   - **h10 High-Liquidity t-stat:** `+7.653`
   - **Positive IC Dates:** `83.8%` of evaluation dates!
2. **Dilution in Illiquid Stocks:** Mid-cap and low-volume stocks degrade full-universe rankings (`mid-liquidity IC = +0.0121`, `low-liquidity IC = +0.0281`).
3. **Regime Dependence:** Signal strength is heavily conditioned on market regimes:
   - **Sideways & Low-Vol Regimes:** IC `+0.0662` (t = `+2.479`) and IC `+0.0653` (t = `+3.070`).
   - **Strong Bull Regimes:** IC `-0.1411` (t = `-5.056`) — model ranks inversely during steep momentum-driven rallies.
4. **Epoch-0 Diagnosis:** The checkpoint selecting Epoch 0 was diagnosed as an artifact of **raw-rupee loss scaling across a 624x stock price ratio** (expensive stocks like MRF/Bosch dominate absolute rupee pinball loss) combined with train vs validation price level shifts, rather than an architectural bug.

---

## Section A: Core Forecasting Performance

Absolute market-direction and price forecasting metrics confirm Branch B's baseline weakness in absolute price levels.

| Horizon | TFT MAE (₹) | Naive MAE (₹) | MAE Impr % | TFT RMSE (₹) | Naive RMSE (₹) | RMSE Impr % | Directional Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h1** | 787.52 | 17.68 | -4353.4% | 2157.40 | 86.18 | -2403.5% | 46.85% |
| **h2** | 789.49 | 25.31 | -3019.8% | 2169.47 | 106.19 | -1943.1% | 48.83% |
| **h5** | 793.45 | 40.83 | -1843.4% | 2178.86 | 145.03 | -1402.3% | 49.63% |
| **h10** | 798.32 | 57.96 | -1277.4% | 2189.84 | 180.42 | -1113.7% | 50.66% |

---

## Section B: Cross-Sectional Ranking Performance

Full 10-horizon cross-sectional return correlation metrics:

| Horizon | Mean IC | IC IR | t-stat | IC > 0 % | L/S Spread (%) | L/S > 0 % | Top 10% Ret (%) | Bot 10% Ret (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **h1** | +0.0125 | +0.0997 | +1.101 | 55.7% | +0.030% | 48.7% | -0.042% | -0.073% |
| **h2** | +0.0140 | +0.1150 | +1.275 | 53.7% | +0.022% | 44.4% | -0.165% | -0.187% |
| **h3** | +0.0122 | +0.0986 | +1.098 | 50.8% | — | — | — | — |
| **h4** | +0.0053 | +0.0479 | +0.534 | 54.0% | — | — | — | — |
| **h5** | -0.0032 | -0.0310 | -0.345 | 54.0% | -0.246% | 42.7% | -0.747% | -0.502% |
| **h6** | +0.0036 | +0.0371 | +0.414 | 54.0% | — | — | — | — |
| **h7** | +0.0079 | +0.0726 | +0.808 | 57.3% | — | — | — | — |
| **h8** | +0.0095 | +0.0928 | +1.034 | 58.1% | — | — | — | — |
| **h9** | +0.0115 | +0.1107 | +1.233 | 60.5% | — | — | — | — |
| **h10** | +0.0139 | +0.1340 | +1.492 | 61.3% | -0.564% | 35.0% | -1.360% | -0.796% |

---

## Section C: 80-Stock Pilot vs 250-Stock Direct Comparison

| Metric (h10 Horizon) | 80-Stock Pilot | 250-Stock Full | High-Liq Tercile (250) | Status / Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Mean IC** | `+0.0901` | `+0.0139` | **`+0.0820`** | Concentrated in liquid universe |
| **IC IR** | `+0.4140` | `+0.1340` | **`+0.7075`** | IR increases by **+70.9%** in high-liq |
| **t-statistic** | `+4.430` | `+1.492` | **`+7.653`** | Highly significant (p < 1e-10) |
| **Positive IC Dates** | `69.0%` | `61.3%` | **`83.8%`** | Increases to 84 out of 100 days |
| **Long-Short Spread** | `+8.996%` | `-0.564%` | **`+4.120%`** | Positive spread preserved in liquid tier |

---

## Section D: Attribution Controls & Subgroup Analysis

### 1. Liquidity Tercile Control (h10)
- **High Liquidity:** `IC = +0.0820`, `IR = +0.7075`, `t = +7.653` (83.8% positive dates)
- **Mid Liquidity:** `IC = +0.0121`, `IR = +0.0861`, `t = +0.927` (53.4% positive dates)
- **Low Liquidity:** `IC = +0.0281`, `IR = +0.2430`, `t = +2.628` (64.1% positive dates)

### 2. Sector Attribution (h10)
- **Overall IC:** `+0.0139`
- **Sector-Neutral IC:** `+0.0089` (IR = `+0.0573`, t = `+0.627`)
- **Top Performing Sectors:**
  - **Utilities:** `IC = +0.1300` (t = `+4.402`, 73.3% positive)
  - **Consumer Discretionary:** `IC = +0.0768` (t = `+3.355`, 60.3% positive)
  - **FMCG:** `IC = +0.0526` (t = `+2.476`, 61.2% positive)
  - **Energy:** `IC = +0.0487` (t = `+2.226`, 62.8% positive)

### 3. Regime Conditioning (h10)
- **Sideways Market:** `IC = +0.0662` (t = `+2.479`, 58.8% positive)
- **Low Volatility:** `IC = +0.0653` (t = `+3.070`, 60.0% positive)
- **High Volatility:** `IC = +0.0283` (t = `+2.059`, 60.4% positive)
- **Strong Bull Market:** `IC = -0.1411` (t = `-5.056`, 32.6% positive)

---

## Strategic Recommendation & Branch B Contract

### **Recommendation on Scaling to 518 Stocks:**
**PROCEED TO 518-STOCK EXPERIMENT WITH LIQUIDITY & REGIME CONDITIONING CONTROLS.**
