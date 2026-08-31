"""Tests for trainer loop, early stopping, and loss computation."""
import tempfile
import numpy as np
import pytest
import torch

from branch_c.config import BranchCConfig, ModelConfig, TIMEFRAMES
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.dataset import create_dataloaders
from branch_c.training.trainer import BranchCTrainer


def make_dummy_samples(n=20):
    samples = []
    for i in range(n):
        s = {
            f"x_{tf}": np.random.randn(15, 12).astype(np.float32)
            for tf in TIMEFRAMES
        }
        s["assessment_features"] = np.random.randn(7 * 12).astype(np.float32)
        s["target"] = np.float32(np.random.randn() * 0.05)
        s["company_id"] = i % 3 + 1
        s["timestamp"] = f"2024-01-02 {i:02d}:00:00"
        samples.append(s)
    return samples


def test_trainer_fit_smoke(tmp_path):
    train_samples = make_dummy_samples(16)
    val_samples = make_dummy_samples(8)

    train_loader, val_loader, _ = create_dataloaders(
        train_samples, val_samples, batch_size=4
    )

    m_cfg = ModelConfig(
        encoder_input_dim=12,
        encoder_hidden_dim=16,
        memory_projection_dim=8,
        fusion_hidden_dim=32,
        head_hidden_dims=[16],
    )
    b_cfg = BranchCConfig(model=m_cfg)
    b_cfg.training.max_epochs = 2

    model = MultiTimeframeTLSTM(m_cfg)
    trainer = BranchCTrainer(model=model, cfg=b_cfg, device=torch.device("cpu"))

    res = trainer.fit(train_loader, val_loader, artifact_dir=tmp_path)

    assert res["epochs_trained"] == 2
    assert len(res["history"]) == 2
    assert "val_ic" in res["history"][0]
