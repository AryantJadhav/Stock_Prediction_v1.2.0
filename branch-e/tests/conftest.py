"""conftest.py -- stub torch/transformers so the fast, pure-logic tests in
this directory (marketaux parsing, pipeline aggregation) can run without the
actual FinBERT model or a torch install present. Mirrors the same pattern
branch-b/tests/conftest.py already uses for pytorch_forecasting/torch.

pipeline.py imports finbert_sentiment.py at module level, which imports
torch/transformers -- so even tests that never call score_texts() would fail
to import branch_e.pipeline at all without these stubs in a fresh environment
that hasn't pip-installed the ML deps yet.

These stubs are NOT sufficient to actually run FinBERT -- test_finbert_sentiment
scoring for real requires the genuine torch+transformers install and downloads
the real ~440MB model on first use; that is intentionally not covered by the
automated test suite (too slow/heavy for routine test runs).
"""
from __future__ import annotations

import sys
import types


def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = None  # type: ignore[attr-defined]
    return mod


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


torch_stub = _make_stub("torch")
torch_stub.cuda = _FakeCuda()
torch_stub.no_grad = lambda: _NullContext()
torch_stub.softmax = lambda *a, **kw: None


class _NullContext:
    def __enter__(self): return self
    def __exit__(self, *exc): return False


transformers_stub = _make_stub("transformers")
transformers_stub.AutoModelForSequenceClassification = object
transformers_stub.AutoTokenizer = object

sys.modules.setdefault("torch", torch_stub)
sys.modules.setdefault("transformers", transformers_stub)
