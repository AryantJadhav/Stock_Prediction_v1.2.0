import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.train_all import (
    COMPLETION_SCHEMA,
    _remote_completion,
    is_complete,
    publish_completion,
)


def test_is_complete_local_trained(tmp_path: Path) -> None:
    """Test valid local model + progress file -> complete."""
    symbol = "TEST"
    frame = "3m"
    model_path = tmp_path / f"{symbol}_{frame}.keras"
    model_path.write_bytes(b"dummy model data")
    progress_path = tmp_path / f"{symbol}_{frame}.progress.json"
    progress_path.write_text(json.dumps({"status": "complete", "completed_epochs": 20}))

    assert is_complete(model_path, epochs=20) is True
    assert is_complete(model_path, epochs=30) is False  # higher epoch requirement


def test_is_complete_skipped_insufficient_data(tmp_path: Path) -> None:
    """Test skipped-insufficient-data -> treated as resolved without .keras file."""
    symbol = "TEST"
    frame = "45m"
    model_path = tmp_path / f"{symbol}_{frame}.keras"
    progress_path = tmp_path / f"{symbol}_{frame}.progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "status": "skipped-insufficient-data",
                "completed_epochs": 0,
                "reason": "3923 training windows, below the 5000 floor",
            }
        )
    )

    # Note: .keras file does NOT exist
    assert not model_path.exists()
    assert is_complete(model_path, epochs=20) is True


def test_is_complete_remote_files(tmp_path: Path) -> None:
    """Test remote .keras model existence recognized via remote_files set."""
    symbol = "360ONE"
    frame = "3m"
    model_path = tmp_path / f"{symbol}_{frame}.keras"
    progress_path = tmp_path / f"{symbol}_{frame}.progress.json"
    progress_path.write_text(json.dumps({"status": "complete", "completed_epochs": 20}))

    # Model file does NOT exist on local tmp_path, but is in remote_files
    remote_files = {f"{symbol}_3m.keras", f"{symbol}_3m.progress.json"}
    assert not model_path.exists()
    assert is_complete(model_path, epochs=20, remote_files=remote_files) is True

    # Missing from remote_files -> not complete
    assert is_complete(model_path, epochs=20, remote_files=set()) is False


def test_is_complete_corrupt_progress(tmp_path: Path) -> None:
    """Test corrupt or invalid progress file -> not complete."""
    symbol = "TEST"
    frame = "15m"
    model_path = tmp_path / f"{symbol}_{frame}.keras"
    model_path.write_bytes(b"dummy")
    progress_path = tmp_path / f"{symbol}_{frame}.progress.json"
    progress_path.write_text("INVALID JSON {{{")

    assert is_complete(model_path, epochs=20) is False


def test_partial_remote_resume_outstanding(tmp_path: Path) -> None:
    """Test partial remote models (3m, 5m, 15m valid, 45m skipped, 1h, 1d missing)."""
    symbol = "360ONE"
    timeframes = ["3m", "5m", "15m", "45m", "1h", "1d"]
    epochs = 20
    remote_files = {
        "360ONE_3m.keras",
        "360ONE_3m.progress.json",
        "360ONE_5m.keras",
        "360ONE_5m.progress.json",
        "360ONE_15m.keras",
        "360ONE_15m.progress.json",
        "360ONE_45m.progress.json",
    }

    # Write progress files to tmp_path as if synced from remote
    (tmp_path / "360ONE_3m.progress.json").write_text(
        json.dumps({"status": "complete", "completed_epochs": 20})
    )
    (tmp_path / "360ONE_5m.progress.json").write_text(
        json.dumps({"status": "complete", "completed_epochs": 20})
    )
    (tmp_path / "360ONE_15m.progress.json").write_text(
        json.dumps({"status": "complete", "completed_epochs": 20})
    )
    (tmp_path / "360ONE_45m.progress.json").write_text(
        json.dumps(
            {
                "status": "skipped-insufficient-data",
                "reason": "below window floor",
            }
        )
    )

    outstanding = [
        frame
        for frame in timeframes
        if not is_complete(
            tmp_path / f"{symbol}_{frame}.keras", epochs, remote_files
        )
    ]

    # Only 1h and 1d should be outstanding!
    assert outstanding == ["1h", "1d"]


def test_remote_completion_with_max_rows() -> None:
    """Test _remote_completion validates complete.json schema and max_rows."""
    mock_record = {
        "schema": COMPLETION_SCHEMA,
        "status": "complete",
        "symbol": "360ONE",
        "experiment": "test_exp",
        "epochs": 20,
        "max_rows": 100000,
        "timeframes": {"3m": {}, "5m": {}, "15m": {}, "45m": {}, "1h": {}, "1d": {}},
    }

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=json.dumps(mock_record))
        ok, reason = _remote_completion(
            remote="gdrive:models",
            symbol="360ONE",
            experiment="test_exp",
            timeframes=["3m", "5m", "15m", "45m", "1h", "1d"],
            epochs=20,
            max_rows=100000,
        )
        assert ok is True
        assert reason == "verified on Drive"

        # Mismatched max_rows should fail verification
        ok_mismatch, reason_mismatch = _remote_completion(
            remote="gdrive:models",
            symbol="360ONE",
            experiment="test_exp",
            timeframes=["3m", "5m", "15m", "45m", "1h", "1d"],
            epochs=20,
            max_rows=50000,
        )
        assert ok_mismatch is False
        assert "source-row limit" in reason_mismatch


def test_publish_completion_all_outcomes(tmp_path: Path) -> None:
    """Test publishing completion when all timeframes have terminal outcomes."""
    symbol = "360ONE"
    timeframes = ["3m", "45m"]
    remote_files = {"360ONE_3m.keras", "360ONE_3m.progress.json", "360ONE_45m.progress.json"}

    (tmp_path / "360ONE_3m.progress.json").write_text(
        json.dumps({"status": "complete", "completed_epochs": 20})
    )
    (tmp_path / "360ONE_45m.progress.json").write_text(
        json.dumps({"status": "skipped-insufficient-data"})
    )

    log_messages = []

    def mock_log(msg: str) -> None:
        log_messages.append(msg)

    with patch("subprocess.run") as mock_run:
        # Mock rclone copyto and _remote_completion check
        def subprocess_side_effect(cmd, **kwargs):
            if "copyto" in cmd:
                return MagicMock(returncode=0)
            if "cat" in cmd:
                record = {
                    "schema": COMPLETION_SCHEMA,
                    "status": "complete",
                    "symbol": symbol,
                    "experiment": "exp1",
                    "epochs": 20,
                    "max_rows": 0,
                    "timeframes": {"3m": {}, "45m": {}},
                }
                return MagicMock(returncode=0, stdout=json.dumps(record))
            return MagicMock(returncode=0)

        mock_run.side_effect = subprocess_side_effect

        published = publish_completion(
            models_dir=tmp_path,
            symbol=symbol,
            remote="gdrive:models",
            experiment="exp1",
            timeframes=timeframes,
            epochs=20,
            max_rows=0,
            log=mock_log,
            remote_files=remote_files,
        )

        assert published is True
        marker_file = tmp_path / f"{symbol}_complete.json"
        assert marker_file.exists()
        record_content = json.loads(marker_file.read_text())
        assert record_content["symbol"] == symbol
        assert record_content["timeframes"]["3m"]["status"] == "complete"
        assert record_content["timeframes"]["45m"]["status"] == "skipped-insufficient-data"
