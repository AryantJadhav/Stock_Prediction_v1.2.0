"""Central configuration for Branch C.

All hyperparameters, paths, and architectural choices are defined here
as dataclasses and loaded from YAML config files. No magic constants
scattered through the codebase.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# ── Locked timeframes ──────────────────────────────────────────────
TIMEFRAMES: Tuple[str, ...] = ("1m", "3m", "5m", "15m", "45m", "1h", "1d")

# NSE trading session boundaries (IST, no timezone object stored)
NSE_OPEN_HOUR, NSE_OPEN_MIN = 9, 15
NSE_CLOSE_HOUR, NSE_CLOSE_MIN = 15, 29


@dataclass
class DataConfig:
    """Paths and data-loading settings."""
    data_root: str = "./data"
    output_root: str = "./artifacts"
    # Minimum rows a stock must have (across all timeframes) to be included
    min_bars_per_stock: int = 50_000
    # Column mapping — the loader normalises to these names
    col_timestamp: str = "timestamp"
    col_open: str = "open"
    col_high: str = "high"
    col_low: str = "low"
    col_close: str = "close"
    col_volume: str = "volume"
    col_company: str = "company_id"


@dataclass
class FeatureConfig:
    """Feature engineering parameters."""
    use_ohlcv: bool = True
    use_log_return: bool = True
    use_range_pct: bool = True
    use_volume_change: bool = True
    use_close_to_vwap: bool = True
    use_rsi: bool = True
    rsi_period: int = 14
    use_macd: bool = True
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # Total features per timeframe (computed dynamically)
    # OHLCV(5) + log_return(1) + range_pct(1) + vol_change(1)
    # + close_to_vwap(1) + rsi(1) + macd(2) = 12


@dataclass
class SequenceConfig:
    """Per-timeframe sequence lengths (number of historical bars)."""
    seq_1m: int = 374
    seq_3m: int = 250
    seq_5m: int = 225
    seq_15m: int = 200
    seq_45m: int = 160
    seq_1h: int = 180
    seq_1d: int = 120

    def as_dict(self) -> Dict[str, int]:
        return {
            "1m": self.seq_1m, "3m": self.seq_3m, "5m": self.seq_5m,
            "15m": self.seq_15m, "45m": self.seq_45m,
            "1h": self.seq_1h, "1d": self.seq_1d,
        }


@dataclass
class SplitConfig:
    """Chronological train / validation / test dates."""
    train_start: str = "2020-04-01"
    train_end: str = "2024-06-30"
    embargo_days: int = 10
    val_start: str = "2024-07-15"
    val_end: str = "2025-06-30"
    test_start: str = "2025-07-15"
    test_end: str = "2026-04-08"


@dataclass
class ModelConfig:
    """TLSTM architecture hyperparameters."""
    # Per-timeframe LSTM encoder
    encoder_input_dim: int = 12   # features per timeframe
    encoder_hidden_dim: int = 128
    encoder_num_layers: int = 2
    encoder_dropout: float = 0.2
    encoder_bidirectional: bool = False

    # Transductive memory
    locality_eta: float = 10.0    # η — controls transductive focus sharpness
    memory_projection_dim: int = 64

    # Gated fusion
    fusion_hidden_dim: int = 256
    fusion_dropout: float = 0.2

    # Prediction head
    head_hidden_dims: List[int] = field(default_factory=lambda: [128, 64])
    head_dropout: float = 0.3
    output_dim: int = 1           # 5-day return prediction

    # Number of timeframes (locked)
    num_timeframes: int = 7


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    seed: int = 42
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 50
    patience: int = 10            # early-stopping patience
    gradient_clip: float = 1.0
    num_workers: int = 4
    pin_memory: bool = True
    mixed_precision: bool = True
    # Target horizons.
    #
    # Each entry is (label, minutes_ahead). A minutes value of 0 means "one
    # trading DAY ahead", which cannot be expressed in intraday minutes because
    # the gap between sessions varies with weekends and holidays -- it is
    # resolved against the daily bar series instead.
    #
    # Intraday targets never cross the overnight gap: if the horizon runs past
    # the session close the sample is dropped rather than silently measured
    # across the break, which would blend an overnight jump into a 5-minute
    # move.
    # Matches Branch A's TIMEFRAMES exactly, so the branches are comparable
    # horizon for horizon in the assembler. 30m was dropped deliberately:
    # Branch A never defined it, and an extra horizon here would produce a
    # column the other branches cannot fill.
    # (label, minutes_ahead). Each horizon is 3x its candle period, not 1x.
    #
    # Why 3x: a prediction that only reaches one candle ahead has expired before
    # it can be acted on -- ticks must be ingested, features computed, the model
    # run and an order placed, and that takes minutes. Three candles of lead
    # time makes the forecast usable when it arrives.
    #
    # It also helps the labels. At a 3-minute horizon 96.4% of moves fell inside
    # +/-0.5%, so NO_TRADE swamped everything; a longer horizon produces larger
    # moves and a more even class split.
    #
    # 0 minutes means "N trading DAYS ahead" -- resolved on the daily series,
    # since the gap between sessions varies with weekends and holidays.
    horizons: List[Tuple[str, int]] = field(default_factory=lambda: [
        ("3m", 9), ("5m", 15), ("15m", 45),
        ("45m", 135), ("1h", 180), ("1d", 0),
    ])
    # Trading days ahead for horizons whose minutes value is 0 (also 3x).
    daily_horizon_days: int = 3
    # Retained so single-horizon configs and the 5-day checkpoints still load.
    forecast_horizon_days: int = 5
    # Checkpointing
    save_top_k: int = 3
    checkpoint_metric: str = "val_ic"
    checkpoint_mode: str = "max"


@dataclass
class BranchCConfig:
    """Top-level configuration aggregating all sub-configs."""
    experiment_name: str = "tlstm_v1"
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    sequences: SequenceConfig = field(default_factory=SequenceConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # ── Persistence ────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BranchCConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, d: dict) -> "BranchCConfig":
        return cls(
            experiment_name=d.get("experiment_name", "tlstm_v1"),
            data=DataConfig(**d.get("data", {})),
            features=FeatureConfig(**d.get("features", {})),
            sequences=SequenceConfig(**d.get("sequences", {})),
            splits=SplitConfig(**d.get("splits", {})),
            model=ModelConfig(**d.get("model", {})),
            training=TrainingConfig(**d.get("training", {})),
        )

    def config_hash(self) -> str:
        """Deterministic hash of the full configuration for reproducibility."""
        raw = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @property
    def artifact_dir(self) -> Path:
        p = Path(self.data.output_root) / self.experiment_name
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: Optional[str] = None) -> BranchCConfig:
    """Load config from YAML file, CLI env, or defaults."""
    if path and Path(path).exists():
        return BranchCConfig.from_yaml(path)
    env_path = os.environ.get("BRANCH_C_CONFIG")
    if env_path and Path(env_path).exists():
        return BranchCConfig.from_yaml(env_path)
    return BranchCConfig()
