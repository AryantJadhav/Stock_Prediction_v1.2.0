"""conftest.py — stub heavy ML dependencies so data-layer tests run without GPU/torch.

pytest collects this automatically.  The stubs are installed into sys.modules
*before* any branch_b module is imported, so the module-level
``from pytorch_forecasting import ...`` lines in data.py and evaluate.py
never hit the real packages.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from unittest.mock import MagicMock

# Prefer the REAL library wherever it is installed (the Docker image has it).
# Stubs let the data-layer tests run on a bare host, but some behaviour can only
# be verified against the real thing -- notably that GroupNormalizer scales each
# series by its own price level, which a stub cannot model. Without this check
# the setdefault() calls below would shadow a perfectly good installation and
# those tests could never run anywhere.
HAS_REAL_PYTORCH_FORECASTING = importlib.util.find_spec("pytorch_forecasting") is not None


def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = None  # type: ignore[attr-defined]
    return mod


# ---------------------------------------------------------------------------
# pytorch_forecasting stubs
# ---------------------------------------------------------------------------
pf = _make_stub("pytorch_forecasting")
pf_data = _make_stub("pytorch_forecasting.data")
pf_models = _make_stub("pytorch_forecasting.models")
pf_models_tft = _make_stub("pytorch_forecasting.models.temporal_fusion_transformer")
pf_models_tft_tuning = _make_stub(
    "pytorch_forecasting.models.temporal_fusion_transformer.tuning"
)

# TimeSeriesDataSet stub — only needs to be constructible in tests that don't
# actually call build_tft_dataset() end-to-end.
class _FakeTimeSeriesDataSet:  # noqa: N801
    def __init__(self, *a, **kw):
        self._data = kw.get("data", None) or (a[0] if a else None)

class _FakeNaNLabelEncoder:
    def __init__(self, *a, **kw): pass
    def fit(self, series): return self

class _FakeGroupNormalizer:
    def __init__(self, *a, **kw): pass

class _FakeTFT(MagicMock):
    """Minimal TemporalFusionTransformer stand-in."""
    @classmethod
    def load_from_checkpoint(cls, *a, **kw):
        inst = cls()
        inst.dataset_parameters = {}
        return inst

pf.TimeSeriesDataSet = _FakeTimeSeriesDataSet
pf_data.NaNLabelEncoder = _FakeNaNLabelEncoder
pf_data.GroupNormalizer = _FakeGroupNormalizer
pf.TemporalFusionTransformer = _FakeTFT
pf.data = pf_data

if not HAS_REAL_PYTORCH_FORECASTING:
    sys.modules.setdefault("pytorch_forecasting", pf)
    sys.modules.setdefault("pytorch_forecasting.data", pf_data)
    sys.modules.setdefault("pytorch_forecasting.models", pf_models)
    sys.modules.setdefault(
        "pytorch_forecasting.models.temporal_fusion_transformer", pf_models_tft
    )
    sys.modules.setdefault(
        "pytorch_forecasting.models.temporal_fusion_transformer.tuning",
        pf_models_tft_tuning,
    )

# ---------------------------------------------------------------------------
# torch / lightning stubs (imported transitively by some branch_b modules)
# ---------------------------------------------------------------------------
for _name in ("torch", "lightning", "lightning.pytorch",
              "lightning.pytorch.callbacks", "lightning.pytorch.loggers",
              "mlflow", "optuna", "optuna_integration",
              "optuna_integration.pytorch_lightning",
              "matplotlib", "matplotlib.pyplot",
              "sklearn", "sklearn.preprocessing"):
    # Stub only what is genuinely absent. setdefault() alone would insert a stub
    # ahead of a real, installed package that simply had not been imported yet,
    # which would break every test that needs real tensors.
    try:
        _present = importlib.util.find_spec(_name) is not None
    except (ImportError, ValueError):
        _present = False
    if not _present:
        sys.modules.setdefault(_name, _make_stub(_name))
