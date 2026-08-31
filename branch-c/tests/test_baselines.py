"""Tests for Baseline Models."""
import torch
import pytest

from branch_c.config import ModelConfig, TIMEFRAMES
from branch_c.baselines.naive import NaiveBaseline
from branch_c.baselines.lstm import SingleTimeframeLSTM
from branch_c.baselines.mt_lstm import MultiTimeframeLSTM


@pytest.fixture
def synthetic_inputs():
    batch = {
        f"x_{tf}": torch.randn(4, 20, 12)
        for tf in TIMEFRAMES
    }
    batch["assessment_features"] = torch.randn(4, 7 * 12)
    return batch


def test_naive_baseline(synthetic_inputs):
    model = NaiveBaseline()
    out = model(synthetic_inputs)
    assert out["return_pred"].shape == (4, 1)
    assert torch.all(out["return_pred"] == 0.0)


def test_single_lstm_baseline(synthetic_inputs):
    cfg = ModelConfig(encoder_input_dim=12, encoder_hidden_dim=16, head_hidden_dims=[16])
    model = SingleTimeframeLSTM(cfg, target_timeframe="1d")
    out = model(synthetic_inputs)
    assert out["return_pred"].shape == (4, 1)
    assert out["direction_logits"].shape == (4, 3)


def test_multi_timeframe_lstm_baseline(synthetic_inputs):
    cfg = ModelConfig(encoder_input_dim=12, encoder_hidden_dim=16, fusion_hidden_dim=32, head_hidden_dims=[16])
    model = MultiTimeframeLSTM(cfg)
    out = model(synthetic_inputs)
    assert out["return_pred"].shape == (4, 1)
    assert out["direction_logits"].shape == (4, 3)
