# Branch C — Transductive LSTM Memory Branch

[![Model](https://img.shields.io/badge/Branch-C%20(Memory)-blue)](https://github.com)
[![Status](https://img.shields.io/badge/Status-CLOSED%20%E2%80%94%20Category%20C-red)](BRANCH_C_FINAL_STATUS.md)
[![Target](https://img.shields.io/badge/Target-5--Day%20Forward%20Return-orange)](https://github.com)
[![Timeframes](https://img.shields.io/badge/Timeframes-1m%20%7C%203m%20%7C%205m%20%7C%2015m%20%7C%2045m%20%7C%201h%20%7C%201d-purple)](https://github.com)

> **This branch is closed.** The model was trained, evaluated once against a
> decision gate frozen beforehand, and **failed all four criteria**. A later
> measurement showed that blending it with Branch B makes Branch B *worse*, so it
> is not usable as a diversifying input either. The code and data below are
> sound; the result is negative. See
> [BRANCH_C_FINAL_STATUS.md](BRANCH_C_FINAL_STATUS.md).

Branch C is the dedicated **Historical Memory Branch** of the stock prediction system. It implements a multi-timeframe Transductive LSTM (T-LSTM) architecture based on Karevan & Suykens (2020) and Peivandizadeh et al. (2024), capturing recurring historical market regimes and dynamically weighting past hidden states according to their cosine similarity to the current live market assessment point.

---

## 📁 Directory Structure

```
branch-c/
├── branch_c/
│   ├── __init__.py               # Package metadata & version exports
│   ├── config.py                 # Dataclasses & YAML config loading
│   ├── schemas.py                # Input, feature, and output schemas
│   ├── data/
│   │   ├── __init__.py
│   │   ├── validation.py         # OHLCV validation & cleaning
│   │   ├── alignment.py          # Strict timestamp alignment & no-lookahead checks
│   │   ├── features.py           # 12 deterministic features & train-only normalization
│   │   ├── sequences.py          # Multi-timeframe sequence generation
│   │   ├── splits.py             # Chronological train/val/test splits + 10-day embargo
│   │   └── loader.py             # Parquet dataset discovery & loading
│   ├── models/
│   │   ├── __init__.py
│   │   ├── timeframe_encoder.py  # Independent LSTM encoders per timeframe
│   │   ├── transductive_memory.py# Transductive cosine similarity memory module
│   │   ├── fusion.py             # Gated multi-timeframe representation fusion
│   │   ├── prediction_head.py    # 5-day return regression & directional classification
│   │   └── tlstm.py              # Full MultiTimeframeTLSTM architecture
│   ├── baselines/
│   │   ├── __init__.py
│   │   ├── naive.py              # Zero-return / carry-forward baseline
│   │   ├── lstm.py               # Single-timeframe standard LSTM
│   │   └── mt_lstm.py            # Multi-timeframe LSTM without transductive memory
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dataset.py            # PyTorch Dataset & DataLoader
│   │   ├── callbacks.py          # Early stopping & metric tracking
│   │   ├── checkpoint.py         # Atomic save/load with SHA256 integrity checks
│   │   └── trainer.py            # Mixed-precision PyTorch trainer
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py            # MAE, RMSE, DA, Rank IC, IC IR, t-stat
│   │   ├── evaluate.py           # Evaluation runner generating test_metrics.json
│   │   ├── ablation.py           # Timeframe zero-out & model ablation runners
│   │   └── regime_analysis.py    # Volatility & trend regime partitioning
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predict.py            # Production inference generating parquet + JSON
│   └── cli.py                    # Unified CLI entrypoint
├── configs/
│   ├── default.yaml              # Default TLSTM settings
│   ├── tlstm.yaml                # Production TLSTM configuration
│   ├── mt_lstm.yaml              # Multi-timeframe LSTM baseline config
│   └── baseline_lstm.yaml        # Single-timeframe baseline config
├── docs/
│   ├── TLSTM_DESIGN.md           # Mathematical formulation & transductive theory
│   ├── DATA_SCHEMA.md            # Parquet input/output & feature documentation
│   └── TRAINING_GUIDE.md         # Operational command reference
├── tests/
│   ├── test_data_validation.py   # OHLCV cleaning & checks
│   ├── test_alignment.py         # Multi-timeframe timestamp alignment
│   ├── test_features.py          # Deterministic feature engineering
│   ├── test_sequences.py         # Lookback sequence construction
│   ├── test_tlstm.py             # Forward/backward pass & gradient checks
│   ├── test_no_leakage.py        # Strict zero-lookahead assertions
│   ├── test_inference.py         # Production inference & checksums
│   ├── test_trainer.py           # End-to-end trainer smoke tests
│   └── test_baselines.py         # Baseline model verification
├── Dockerfile                    # CUDA-enabled production image
├── .dockerignore
├── docker-compose.yml
├── requirements.txt
├── run_branch_c.py               # Top-level executable script
```

---

## 🚀 Quick Execution

### Run Local Unit Tests
```bash
pytest tests/ -v
```

### Docker Execution
```bash
# Build image
docker build -t branch-c:local .

# Run tests inside container
docker run --rm branch-c:local -m pytest tests/ -v
```
