"""Production CLI for Main Assembler."""

from __future__ import annotations

import argparse
from pathlib import Path

from assembler.config import AssemblerConfig
from assembler.pipeline import AssemblerPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Main Assembler Production CLI")
    parser.add_argument("--branch-b", type=Path, required=True, help="Path to Branch B predictions parquet")
    parser.add_argument("--output-dir", type=Path, default=Path("production/assembler"), help="Output directory")

    args = parser.parse_args()
    config = AssemblerConfig(output_dir=args.output_dir)
    pipeline = AssemblerPipeline(config)

    print(f"[assembler] Loading Branch B predictions from {args.branch_b} ...")
    res = pipeline.run_pipeline(args.branch_b, args.output_dir)
    print(f"[assembler] Successfully generated {len(res)} assembled predictions in {args.output_dir}")


if __name__ == "__main__":
    main()
