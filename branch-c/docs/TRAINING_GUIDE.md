# Branch C — Training & Operation Guide

> Complete reference for running Branch C training, validation, evaluation, and production inference.

---

## 1. Quickstart Commands

### Validate Multi-Timeframe Dataset
```bash
python run_branch_c.py validate-data --data-root /app/data --sample-limit 20
```

### Train Multi-Timeframe TLSTM Model
```bash
python run_branch_c.py train \
  --config configs/tlstm.yaml \
  --data-root /app/data \
  --output-dir /app/artifacts/tlstm_prod_v1 \
  --model-type tlstm
```

### Train Baselines for Ablation Comparison
```bash
# 1. Naive Baseline
python run_branch_c.py train --model-type naive --data-root /app/data

# 2. Single-Timeframe Daily LSTM Baseline
python run_branch_c.py train --config configs/baseline_lstm.yaml --model-type lstm --data-root /app/data

# 3. Multi-Timeframe LSTM without Transductive Memory
python run_branch_c.py train --config configs/mt_lstm.yaml --model-type mt_lstm --data-root /app/data
```

### Evaluate on Untouched Test Set
```bash
python run_branch_c.py evaluate \
  --checkpoint /app/artifacts/tlstm_prod_v1/model.ckpt \
  --config configs/tlstm.yaml \
  --output-dir /app/artifacts/tlstm_prod_v1/evaluation
```

### Run Production Inference
```bash
python -m branch_c.inference.predict \
  --checkpoint /app/artifacts/tlstm_prod_v1/model.ckpt \
  --output-dir /app/artifacts/predictions
```

---

## 2. Chronological Split & Embargo Settings

- **Train Period:** `2020-04-01` to `2024-06-30` (~4.25 years)
- **Embargo 1:** `2024-07-01` to `2024-07-12` (10 trading days purge)
- **Validation Period:** `2024-07-15` to `2025-06-30` (~1 year)
- **Embargo 2:** `2025-07-01` to `2025-07-12` (10 trading days purge)
- **Test Period:** `2025-07-15` to `2026-04-08` (~9 months, strictly untouched during tuning)
