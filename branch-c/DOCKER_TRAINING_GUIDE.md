# Branch C — Remote RTX 4090 Server / Other PC Training Guide

> **Target Docker Image:** `aryant050/branch-c:tlstm-v1`  
> **Server IP:** `100.123.112.36` (or any CUDA-enabled Linux/Windows machine)  
> **GPU Requirement:** NVIDIA GPU with $\ge 12\text{ GB}$ VRAM (e.g., RTX 4090, RTX 3090, A100, H100)

---

## 1. Prerequisites on the Other PC / Server

### 1.1 NVIDIA Drivers & Container Toolkit
Ensure NVIDIA GPU drivers and NVIDIA Container Toolkit are installed:
```bash
# Verify NVIDIA GPU
nvidia-smi

# Verify Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### 1.2 Directory Setup
Create the standard project directory layout on the server:
```bash
mkdir -p /opt/branch-c/data
mkdir -p /opt/branch-c/artifacts
```

Ensure the 7 timeframe Parquet directories are placed under `/opt/branch-c/data/`:
```
/opt/branch-c/data/
├── 1m/
├── 3m/
├── 5m/
├── 15m/
├── 45m/
├── 1h/
└── 1d/
```

---

## 2. Pulling the Docker Image

Log in to Docker Hub and pull the pre-built, verified image:
```bash
# Pull the immutable versioned image
docker pull aryant050/branch-c:tlstm-v1

# Verify image is present
docker images | grep branch-c
```

---

## 3. Step-by-Step Training Execution

### Step 1: Data Integrity Validation
Run a fast quality check against the multi-timeframe dataset:
```bash
docker run --rm \
  -v /opt/branch-c/data:/app/data:ro \
  aryant050/branch-c:tlstm-v1 \
  validate-data --data-root /app/data --sample-limit 50
```

### Step 2: Train the Production Multi-Timeframe TLSTM Model
Launch the GPU training run:
```bash
docker run --gpus all --rm \
  --name branch-c-tlstm-train \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  train \
    --config /app/configs/tlstm.yaml \
    --data-root /app/data \
    --output-dir /app/artifacts/tlstm_prod_v1 \
    --model-type tlstm \
    --epochs 50 \
    --batch-size 256
```

To run in the background with persistent logging:
```bash
docker run --gpus all -d \
  --name branch-c-tlstm-train \
  --restart unless-stopped \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  train \
    --config /app/configs/tlstm.yaml \
    --data-root /app/data \
    --output-dir /app/artifacts/tlstm_prod_v1 \
    --model-type tlstm

# Monitor live training logs:
docker logs -f branch-c-tlstm-train
```

### Step 3: Train Baselines for Comparative Evaluation
Run the baseline experiments to isolate the value of transductive conditioning and multi-timeframe resolution:

```bash
# Baseline 1: Naive Persistence Baseline
docker run --rm \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  train --model-type naive --data-root /app/data --output-dir /app/artifacts/naive_baseline

# Baseline 2: Single-Timeframe Daily LSTM Baseline
docker run --gpus all --rm \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  train --config /app/configs/baseline_lstm.yaml --model-type lstm --data-root /app/data --output-dir /app/artifacts/single_lstm

# Baseline 3: Multi-Timeframe LSTM (Without Transductive Memory)
docker run --gpus all --rm \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  train --config /app/configs/mt_lstm.yaml --model-type mt_lstm --data-root /app/data --output-dir /app/artifacts/mt_lstm
```

---

## 4. Model Evaluation on Untouched Test Set

After training completes, evaluate the trained TLSTM checkpoint against the held-out test split (`2025-07-15` to `2026-04-08`):
```bash
docker run --gpus all --rm \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  aryant050/branch-c:tlstm-v1 \
  evaluate \
    --checkpoint /app/artifacts/tlstm_prod_v1/model.ckpt \
    --config /app/configs/tlstm.yaml \
    --output-dir /app/artifacts/tlstm_prod_v1/evaluation
```

This will generate:
- `/opt/branch-c/artifacts/tlstm_prod_v1/evaluation/test_metrics.json`
- `/opt/branch-c/artifacts/tlstm_prod_v1/evaluation/evaluation_report.md`

---

## 5. Production Inference Generation

Generate production signals for integration with the Main Assembler:
```bash
docker run --gpus all --rm \
  -v /opt/branch-c/data:/app/data:ro \
  -v /opt/branch-c/artifacts:/app/artifacts:rw \
  --entrypoint python \
  aryant050/branch-c:tlstm-v1 \
  -m branch_c.inference.predict \
    --checkpoint /app/artifacts/tlstm_prod_v1/model.ckpt \
    --output-dir /app/artifacts/predictions
```

Outputs created:
- `/opt/branch-c/artifacts/predictions/branch_c_predictions.parquet`
- `/opt/branch-c/artifacts/predictions/branch_c_predictions.meta.json`

---

## 6. Managing & Stopping Containers

```bash
# Check container status
docker ps -a | grep branch-c

# Stop training safely
docker stop branch-c-tlstm-train

# Remove stopped container
docker rm branch-c-tlstm-train
```
