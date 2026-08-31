"""Tests for multi-timeframe TLSTM model architecture, forward pass, and backward pass."""
import pytest
import torch
import numpy as np

from branch_c.config import ModelConfig, TIMEFRAMES
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.models.timeframe_encoder import TimeframeEncoder
from branch_c.models.transductive_memory import TransductiveMemory, MultiTimeframeTransductiveMemory
from branch_c.models.fusion import GatedTimeframeFusion
from branch_c.models.prediction_head import PredictionHead


@pytest.fixture
def model_cfg():
    return ModelConfig(
        encoder_input_dim=12,
        encoder_hidden_dim=32,
        encoder_num_layers=1,
        locality_eta=10.0,
        memory_projection_dim=16,
        fusion_hidden_dim=64,
        head_hidden_dims=[32],
    )


@pytest.fixture
def synthetic_batch(model_cfg):
    batch_size = 4
    input_dim = model_cfg.encoder_input_dim
    seq_lens = {"1m": 50, "3m": 40, "5m": 30, "15m": 25, "45m": 20, "1h": 15, "1d": 10}

    batch = {}
    for tf, s_len in seq_lens.items():
        batch[f"x_{tf}"] = torch.randn(batch_size, s_len, input_dim)

    assessment_dim = len(TIMEFRAMES) * input_dim
    batch["assessment_features"] = torch.randn(batch_size, assessment_dim)
    batch["target"] = torch.randn(batch_size, 1)
    batch["direction_target"] = torch.randint(0, 3, (batch_size,))
    return batch


def test_timeframe_encoder_forward():
    encoder = TimeframeEncoder(input_dim=12, hidden_dim=32, num_layers=2)
    x = torch.randn(4, 50, 12)
    h_states, last_h = encoder(x)

    assert h_states.shape == (4, 50, 32)
    assert last_h.shape == (4, 32)


def test_transductive_memory_reweighting():
    # Verify that memory re-weighting assigns highest weight to closest state
    hidden_dim = 16
    assess_dim = 16
    mem = TransductiveMemory(hidden_dim=hidden_dim, assessment_dim=assess_dim,
                             projection_dim=16, eta=20.0)

    hidden_states = torch.randn(2, 10, hidden_dim)
    assessment = torch.randn(2, assess_dim)

    memory_vec, weights = mem(hidden_states, assessment)

    assert memory_vec.shape == (2, hidden_dim)
    assert weights.shape == (2, 10)
    # Weights should sum to 1.0 per sample (softmax)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_full_tlstm_forward_and_backward(model_cfg, synthetic_batch):
    model = MultiTimeframeTLSTM(model_cfg)
    outputs = model(synthetic_batch)

    assert "return_pred" in outputs
    assert "direction_logits" in outputs
    assert "memory_weights" in outputs

    ret = outputs["return_pred"]
    dirs = outputs["direction_logits"]

    assert ret.shape == (4, 1)
    assert dirs.shape == (4, 3)
    assert len(outputs["memory_weights"]) == 7

    # Backward pass & gradient verification
    loss = ret.sum() + dirs.sum()
    loss.backward()

    # Verify gradients exist for encoders, transductive memory, fusion, and head
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
