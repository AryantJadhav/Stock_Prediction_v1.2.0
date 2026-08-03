"""One-command pipeline: build shards -> train -> evaluate.

Instead of retyping long flag lists for each stage (and risking a mismatch
between them -- e.g. training with a VIX file and evaluating without one, which
silently makes the metrics meaningless), settings live in a single JSON config
and every stage reads from it.

Each stage runs in its own subprocess. That is deliberate: it guarantees GPU
memory and CUDA context from the training stage are fully released before
evaluation starts, which a single long-lived process does not reliably do.

Resume behaviour, consistent with the rest of Branch B:

  * The pipeline records finished stages in ``pipeline-state.json`` and skips
    them on re-run.
  * Skipping is *not* the main resume mechanism though -- each stage is already
    independently restart-safe (``build-state.json`` for the builder,
    ``progress.json`` with per-shard granularity for the trainer). So re-running
    the pipeline after an interruption resumes mid-stage, not just mid-pipeline.
  * ``--force`` re-runs stages even if marked complete. ``--stages`` runs a
    subset (e.g. ``--stages train,evaluate``).

Usage
-----
    python -m branch_b.pipeline --config pipeline.json
    python -m branch_b.pipeline --config pipeline.json --stages train
    python -m branch_b.pipeline --config pipeline.json --force

Write a starter config with:

    python -m branch_b.pipeline --init pipeline.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("build", "train", "evaluate")

TEMPLATE = {
    "_comment": "Branch B pipeline config. Paths are relative to where you run the command.",
    "data": "../data/parquet_stocks",
    "as_of": "2026-08-02",
    "start": "2020-01-01",
    "end": "2026-06-30",
    "symbols": None,
    "chunk_months": 3,
    "shards_dir": "artifacts/shards",
    "model_output": "artifacts/models/tft.ckpt",
    "evaluation_dir": "artifacts/evaluation",
    "_eval_window_note": (
        "evaluate.py materializes [eval_start, eval_end) in one pandas frame -- it has no "
        "sharding. Keep this to a bounded window (weeks/months), NOT the full training range, "
        "or it will exhaust RAM. It should sit inside the builder's test split, i.e. the last "
        "15% of [start, end], so you are scoring on data the model never trained on."
    ),
    "eval_start": "2026-04-01",
    "eval_end": "2026-06-30",
    "epochs": 10,
    "batch_size": 128,
    "num_workers": 4,
    "encoder_minutes": 240,
    "horizon_minutes": 60,
    "max_rows": 8000000,
    "learning_rate": None,
    "macro_vix_csv": "../data/macro/VIX.csv",
    "events_dir": "../data/events",
    "rbi_calendar_csv": "../data/rbi_mpc_dates.csv",
    "experiment": "branch-b-strategic-tft-sharded",
    "seed": 42,
}


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; create one with --init {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("data", "as_of", "start", "end", "shards_dir", "model_output",
                               "eval_start", "eval_end")
               if not config.get(key)]
    if missing:
        raise ValueError(f"{path} is missing required keys: {missing}")
    merged = {**TEMPLATE, **config}
    if merged["eval_start"] < merged["start"] or merged["eval_end"] > merged["end"]:
        raise ValueError(
            f"eval window [{merged['eval_start']}, {merged['eval_end']}] falls outside the "
            f"built range [{merged['start']}, {merged['end']}]"
        )
    return merged


def optional(flag: str, value) -> list[str]:
    """Emit ``--flag value`` only when value is set, so unset options fall back
    to each script's own default rather than being forced to the string 'None'."""
    return [flag, str(value)] if value not in (None, "", []) else []


def build_command(config: dict) -> list[str]:
    return [sys.executable, "-m", "branch_b.build_shards",
            "--data", str(config["data"]), "--as-of", str(config["as_of"]),
            "--start", str(config["start"]), "--end", str(config["end"]),
            "--chunk-months", str(config["chunk_months"]),
            "--output", str(config["shards_dir"]),
            "--encoder-minutes", str(config["encoder_minutes"]),
            "--horizon-minutes", str(config["horizon_minutes"]),
            "--max-rows", str(config["max_rows"]),
            *optional("--symbols", config.get("symbols")),
            *optional("--macro-vix-csv", config.get("macro_vix_csv")),
            *optional("--events-dir", config.get("events_dir")),
            *optional("--rbi-calendar-csv", config.get("rbi_calendar_csv"))]


def train_command(config: dict) -> list[str]:
    return [sys.executable, "-m", "branch_b.train_sharded",
            "--shards", str(config["shards_dir"]), "--output", str(config["model_output"]),
            "--epochs", str(config["epochs"]), "--batch-size", str(config["batch_size"]),
            "--num-workers", str(config["num_workers"]),
            "--encoder-minutes", str(config["encoder_minutes"]),
            "--horizon-minutes", str(config["horizon_minutes"]),
            "--experiment", str(config["experiment"]), "--seed", str(config["seed"]),
            *optional("--learning-rate", config.get("learning_rate"))]


def evaluate_command(config: dict) -> list[str]:
    """Evaluation reuses the rolling Lightning checkpoint, not the bare
    state_dict the trainer saves at --model-output: evaluate.py calls
    load_from_checkpoint(), which needs the full Lightning checkpoint including
    dataset_parameters and the stored categorical encoders."""
    model = Path(config["model_output"])
    checkpoint = model.with_name(model.stem + ".checkpoint.ckpt")
    # Bounded window, not [start, end]: evaluate.py has no sharding and would
    # try to materialize the whole training range in one frame.
    return [sys.executable, "-m", "branch_b.evaluate",
            "--data", str(config["data"]), "--as-of", str(config["as_of"]),
            "--start", str(config["eval_start"]), "--end", str(config["eval_end"]),
            "--checkpoint", str(checkpoint),
            "--output-dir", str(config["evaluation_dir"]),
            "--encoder-minutes", str(config["encoder_minutes"]),
            "--horizon-minutes", str(config["horizon_minutes"]),
            "--max-rows", str(config["max_rows"]),
            *optional("--symbols", config.get("symbols")),
            *optional("--macro-vix-csv", config.get("macro_vix_csv")),
            *optional("--events-dir", config.get("events_dir")),
            *optional("--rbi-calendar-csv", config.get("rbi_calendar_csv"))]


COMMANDS = {"build": build_command, "train": train_command, "evaluate": evaluate_command}


def state_file(config: dict) -> Path:
    return Path(config["shards_dir"]).parent / "pipeline-state.json"


def read_state(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_stage(name: str, config: dict, state: dict, path: Path) -> None:
    command = COMMANDS[name](config)
    print(f"\n{'=' * 70}\n[{name}] {' '.join(command)}\n{'=' * 70}", flush=True)
    started = time.time()
    # No capture: the child's tqdm/Lightning progress bars stream straight to the
    # terminal, which is the only feedback available during multi-hour stages.
    result = subprocess.run(command)
    elapsed = round(time.time() - started, 1)
    if result.returncode != 0:
        state["stages"][name] = {"status": "failed", "returncode": result.returncode,
                                 "seconds": elapsed, "at": datetime.now(timezone.utc).isoformat()}
        write_state(path, state)
        raise SystemExit(
            f"[{name}] failed with exit code {result.returncode} after {elapsed}s. "
            f"State saved to {path}; fix the cause and re-run the same pipeline command -- "
            "completed work in this stage is preserved by its own resume file."
        )
    state["stages"][name] = {"status": "complete", "seconds": elapsed,
                             "at": datetime.now(timezone.utc).isoformat()}
    write_state(path, state)
    print(f"[{name}] complete in {elapsed}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("pipeline.json"))
    parser.add_argument("--init", type=Path, default=None,
                        help="Write a starter config to this path and exit")
    parser.add_argument("--stages", default=",".join(STAGES),
                        help=f"Comma-separated subset of: {','.join(STAGES)}")
    parser.add_argument("--force", action="store_true",
                        help="Re-run stages already marked complete")
    args = parser.parse_args()

    if args.init:
        if args.init.exists():
            raise SystemExit(f"refusing to overwrite existing {args.init}")
        args.init.write_text(json.dumps(TEMPLATE, indent=2), encoding="utf-8")
        print(f"wrote {args.init} -- edit it, then run: python -m branch_b.pipeline --config {args.init}")
        return

    config = load_config(args.config)
    requested = [name.strip() for name in args.stages.split(",") if name.strip()]
    unknown = [name for name in requested if name not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; valid stages are {list(STAGES)}")

    path = state_file(config)
    state = read_state(path)
    print(f"config: {args.config}   state: {path}", flush=True)

    for name in STAGES:
        if name not in requested:
            continue
        previous = state["stages"].get(name, {})
        if previous.get("status") == "complete" and not args.force:
            print(f"[{name}] already complete ({previous.get('at')}) -- skipping (use --force to redo)", flush=True)
            continue
        run_stage(name, config, state, path)

    print(f"\npipeline finished. state: {path}", flush=True)


if __name__ == "__main__":
    main()
