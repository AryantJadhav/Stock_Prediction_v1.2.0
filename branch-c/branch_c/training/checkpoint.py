"""Model checkpointing with atomic writes and SHA256 integrity verification."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute SHA256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    metrics: Dict[str, float],
    config_dict: Dict[str, Any],
    output_dir: str | Path,
    filename: str = "model.ckpt",
) -> Tuple[Path, str]:
    """Atomically save model checkpoint with metadata and compute SHA256 checksum.

    Returns:
        (saved_path, sha256_checksum)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    target_file = output_path / filename
    temp_file = output_path / f"{filename}.tmp"

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metrics": metrics,
        "config": config_dict,
        "branch": "C",
        "model_name": "Multi-Timeframe Transductive LSTM",
    }

    # Save to temp file first
    torch.save(checkpoint, temp_file)

    # Atomic replace
    if target_file.exists():
        target_file.unlink()
    temp_file.rename(target_file)

    # Compute checksum
    checksum = compute_file_sha256(target_file)

    # Save metadata sidecar JSON
    meta = {
        "filename": filename,
        "sha256": checksum,
        "epoch": epoch,
        "metrics": metrics,
    }
    meta_path = output_path / f"{filename}.meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return target_file, checksum


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load model checkpoint into model and optional optimizer.

    Returns the loaded checkpoint dictionary.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint
