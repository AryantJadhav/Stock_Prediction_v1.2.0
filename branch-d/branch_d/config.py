"""Typed configuration, loaded from YAML. Paths resolve against the branch-d root."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

BRANCH_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DataConfig:
    stock_corpus: Path
    macro_dir: Path
    macro_files: dict[str, str]          # node id -> csv file name in macro_dir
    start: str
    end: str
    macro_max_staleness_days: int = 7
    min_coverage: float = 0.5
    max_phantom_bars: int = 20


@dataclass(frozen=True)
class GraphConfig:
    correlation_threshold: float = 0.5
    macro_correlation_threshold: float = 0.15
    min_overlap: int = 120
    hard_link_weight: float = 0.5


@dataclass(frozen=True)
class SplitConfig:
    test_blocks: list[tuple[str, str]]
    val_months: int = 6
    embargo_days: int = 5


@dataclass(frozen=True)
class ModelConfig:
    lag: int = 15
    hidden: tuple[int, int] = (16, 32)
    return_clip: float = 5.0


@dataclass(frozen=True)
class TrainConfig:
    seeds: tuple[int, ...] = (42, 43, 44)
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_dates: int = 32
    max_epochs: int = 60
    patience: int = 10
    device: str = "auto"


@dataclass(frozen=True)
class BranchDConfig:
    experiment_name: str
    data: DataConfig
    graph: GraphConfig = field(default_factory=GraphConfig)
    splits: SplitConfig = field(default_factory=lambda: SplitConfig(test_blocks=[]))
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    variants: tuple[str, ...] = ("full", "stock_graph", "no_graph")


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (BRANCH_ROOT / p).resolve()


def load_config(path: str | Path) -> BranchDConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    d = raw["data"]
    data = DataConfig(stock_corpus=_path(d["stock_corpus"]), macro_dir=_path(d["macro_dir"]),
                      macro_files=dict(d["macro_files"]), start=str(d["start"]), end=str(d["end"]),
                      macro_max_staleness_days=int(d.get("macro_max_staleness_days", 7)),
                      min_coverage=float(d.get("min_coverage", 0.5)),
                      max_phantom_bars=int(d.get("max_phantom_bars", 20)))
    s = raw.get("splits", {})
    splits = SplitConfig(test_blocks=[(str(a), str(b)) for a, b in s.get("test_blocks", [])],
                         val_months=int(s.get("val_months", 6)),
                         embargo_days=int(s.get("embargo_days", 5)))
    m = raw.get("model", {})
    model = ModelConfig(lag=int(m.get("lag", 15)), hidden=tuple(m.get("hidden", (16, 32))),
                        return_clip=float(m.get("return_clip", 5.0)))
    t = raw.get("training", {})
    training = TrainConfig(seeds=tuple(t.get("seeds", (42, 43, 44))),
                           learning_rate=float(t.get("learning_rate", 1e-3)),
                           weight_decay=float(t.get("weight_decay", 0.0)),
                           batch_dates=int(t.get("batch_dates", 32)),
                           max_epochs=int(t.get("max_epochs", 60)),
                           patience=int(t.get("patience", 10)),
                           device=str(t.get("device", "auto")))
    return BranchDConfig(experiment_name=raw["experiment_name"], data=data,
                         graph=GraphConfig(**raw.get("graph", {})), splits=splits,
                         model=model, training=training,
                         variants=tuple(raw.get("variants", ("full", "stock_graph", "no_graph"))))
