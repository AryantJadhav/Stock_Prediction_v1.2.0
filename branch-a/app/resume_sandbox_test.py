"""Verify that completed TFRecord chunks are skipped after a restart."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .contextual_tfrecord_builder import CompanyContext, stable_id
from .resumable_contextual_tfrecord_builder import build_timeframe
from .sandbox_test import synthetic_ohlcv


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="branch-a-resume-"))
    context = CompanyContext(stable_id("SANDBOX"), stable_id("NSE"), stable_id("TECH"), stable_id("SOFTWARE"), stable_id("APPLICATION"), stable_id("EQUITY"), 3, ())
    try:
        first = build_timeframe(synthetic_ohlcv(), "SANDBOX", context, "3m", root, 60, 1, 0.001, chunk_size=100)
        second = build_timeframe(synthetic_ohlcv(), "SANDBOX", context, "3m", root, 60, 1, 0.001, chunk_size=100)
        assert first["written"] > 0 and second["written"] == 0 and second["skipped_chunks"] > 0, (first, second)
        print(f"PASS: first={first}; resumed={second}")
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
