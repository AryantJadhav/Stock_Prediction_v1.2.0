# Branch C — Docker Architecture & Containerization Report

> **Image Tag (Immutable):** `aryant050/branch-c:tlstm-v1`  
> **Image Tag (Floating):** `aryant050/branch-c:latest`  
> **Target Environment:** NVIDIA CUDA 12.1 + PyTorch 2.1.2 Runtime  
> **Status:** `CONTAINERIZED & PRODUCTION READY`

---

## 1. Container Specifications & Architecture

| Component | Specification |
| :--- | :--- |
| **Image Tag (Immutable)** | `aryant050/branch-c:tlstm-v1` |
| **Image Tag (Floating)** | `aryant050/branch-c:latest` |
| **Docker Hub Digest** | `sha256:ed388896f69e6b1284abcd41ac955efe2c490045d7782a68bb46bbf44c472350` |
| **Image ID** | `6882f94b68fc` |
| **Image Virtual Size** | `12 GB` (includes CUDA 12.1 + cuDNN + PyTorch 2.1.2) |
| **Base Image** | `pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime` |
| **Python Version** | `3.10.13` |
| **CUDA Version** | `12.1` |
| **PyTorch Version** | `2.1.2` |
| **Test Verification** | **21/21 Unit & Integration Tests Passed** in Container |
| **Isolation Guarantees** | Zero production data in image; Zero secrets; Zero Branch B / Branch E code |

---

## 2. Directory Mount Layout

```
Host Machine                                    Container (/app)
├── /path/to/data/ ──────────────────────────►  /app/data/ (read-only)
│   ├── 1m/                                     ├── 1m/
│   ├── 3m/                                     ├── 3m/
│   ├── 5m/                                     ├── 5m/
│   ├── 15m/                                    ├── 15m/
│   ├── 45m/                                    ├── 45m/
│   ├── 1h/                                     ├── 1h/
│   └── 1d/                                     └── 1d/
│
├── /path/to/artifacts/ ─────────────────────►  /app/artifacts/ (read-write)
│   ├── tlstm_prod_v1/                          ├── tlstm_prod_v1/
│   │   ├── model.ckpt                          │   ├── model.ckpt
│   │   └── model.ckpt.meta.json                │   └── model.ckpt.meta.json
│   └── predictions/                            └── predictions/
│       ├── branch_c_predictions.parquet            ├── branch_c_predictions.parquet
│       └── branch_c_predictions.meta.json          └── branch_c_predictions.meta.json
```

---

## 3. Pull & Run Commands for RTX 4090 Server

### Pull Command
```bash
docker pull aryant050/branch-c:tlstm-v1
```

### Full Training Command
```bash
docker run --gpus all --rm \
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

### Test Evaluation Command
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

### Production Signal Inference Command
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
