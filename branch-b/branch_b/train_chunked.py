"""SUPERSEDED -- use branch_b.build_shards + branch_b.train_sharded instead.

This module was an earlier attempt at large-corpus training that walked the date
range in chunks and re-read/re-prepared Parquet on every pass. It was replaced by
the two-stage build-then-train pair, which follows the same pattern Branch A
already uses (``resumable_contextual_tfrecord_builder.py`` +
``resumable_contextual_training_v2.py``) and is better on three counts:

  * feature preparation happens once in the builder rather than on every pass
  * epochs are real epochs over the whole corpus (shard order shuffled per epoch)
    instead of a sequential drift through time that biases toward recent chunks
  * restart safety uses atomic commits and a config fingerprint, so an
    interrupted or reconfigured run cannot silently produce a mixed dataset

Migration:

    python -m branch_b.build_shards  --data ... --output artifacts\\shards
    python -m branch_b.train_sharded --shards artifacts\\shards --output artifacts\\models\\tft.ckpt

See BRANCH_B_GUIDE.md, "Training in parts".
"""
from __future__ import annotations

import sys

MESSAGE = __doc__


def main() -> None:
    print(MESSAGE, file=sys.stderr)
    raise SystemExit(
        "branch_b.train_chunked is superseded; use branch_b.build_shards then branch_b.train_sharded"
    )


if __name__ == "__main__":
    main()
