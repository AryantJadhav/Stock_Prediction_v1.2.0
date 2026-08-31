"""Tests for production inference engine and checksum verification."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from branch_c.config import BranchCConfig, ModelConfig, TIMEFRAMES
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.checkpoint import save_checkpoint
from branch_c.inference.predict import run_production_inference


@pytest.fixture
def dummy_checkpoint(tmp_path):
    cfg = ModelConfig(encoder_input_dim=12, encoder_hidden_dim=16, memory_projection_dim=8, fusion_hidden_dim=32)
    model = MultiTimeframeTLSTM(cfg)
    ckpt_path, _ = save_checkpoint(
        model=model,
        optimizer=None,
        epoch=1,
        metrics={"val_ic": 0.05},
        config_dict=BranchCConfig(model=cfg).to_dict(),
        output_dir=tmp_path,
        filename="model.ckpt",
    )
    return ckpt_path, cfg


def test_production_inference(dummy_checkpoint, tmp_path):
    ckpt_path, model_cfg = dummy_checkpoint
    b_cfg = BranchCConfig(model=model_cfg)

    # Generate 5 synthetic samples
    samples = []
    for i in range(5):
        s = {
            f"x_{tf}": np.random.randn(20, 12).astype(np.float32)
            for tf in TIMEFRAMES
        }
        s["assessment_features"] = np.random.randn(7 * 12).astype(np.float32)
        s["target"] = np.float32(0.02)
        s["company_id"] = i + 1
        s["timestamp"] = f"2024-01-0{i+1} 15:30:00"
        samples.append(s)

    out_dir = tmp_path / "preds"
    parquet_path, meta_path = run_production_inference(
        model_checkpoint_path=ckpt_path,
        samples=samples,
        output_dir=out_dir,
        config=b_cfg,
        device=torch.device("cpu"),
    )

    assert parquet_path.exists()
    assert meta_path.exists()

    df = pd.read_parquet(parquet_path)
    assert len(df) == 5
    assert "predicted_return_5d" in df.columns
    assert "predicted_direction" in df.columns
    assert "memory_similarity_score" in df.columns
    assert "model_checksum" in df.columns
