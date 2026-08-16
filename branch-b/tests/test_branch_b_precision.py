"""Guard the training precision setting.

fp16 tops out at 65504. This model regresses raw NSE close prices reaching
~Rs.100000, so intermediate activations overflow to inf. pytorch-forecasting
then swaps the non-finite loss for the CONSTANT 1e9 -- see
_base_metrics.py, "Loss is not finite. Resetting it to 1e9" -- and that
constant has no grad_fn, so Lightning dies in backward with "element 0 of
tensors does not require grad and does not have a grad_fn".

Measured on shard chunk-00030 (342,377 windows):
    mask_bias=-inf  fp16 -> detached loss at batch 1
    mask_bias=-1e4  fp16 -> detached loss at batch 1   (the mask is NOT the cause)
    mask_bias=-inf  fp32 -> 25 clean steps, loss 870.0 -> 652.3
    bf16-mixed           -> 30 clean steps, 1.52 GB peak

The failure is silent-ish and expensive: it surfaces only after a real batch
overflows, which is why it survived a CPU smoke test.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def test_default_precision_is_not_fp16() -> None:
    from branch_b.config import ModelConfig

    precision = ModelConfig().precision
    assert precision != "16-mixed", (
        "fp16 overflows on raw NSE prices and yields a constant, gradient-free loss"
    )
    assert precision in {"32-true", "bf16-mixed"}, f"unexpected precision {precision!r}"


def test_trainer_uses_the_configured_precision() -> None:
    """Regression guard: precision used to be hardcoded to 16-mixed at the
    Trainer, so changing ModelConfig had no effect."""
    source = (Path(__file__).parent.parent / "branch_b" / "train_sharded.py").read_text(encoding="utf-8")
    assert 'precision="16-mixed"' not in source, "precision is hardcoded to the broken value"
    assert "model_config.precision" in source, "Trainer must read the configured precision"


def test_precision_is_overridable() -> None:
    from branch_b.config import ModelConfig

    assert ModelConfig(precision="bf16-mixed").precision == "bf16-mixed"


def test_quantiles_still_intact() -> None:
    """The precision fix must not disturb the five-quantile head."""
    from branch_b.config import ModelConfig

    assert len(ModelConfig().quantiles) == 5
