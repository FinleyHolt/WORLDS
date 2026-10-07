"""The run's ledger.

    <run>/episodes.jsonl                    one line per ATTEMPT, appended by the
                                            run-root owner (the batch loop, the
                                            flight harness) when the attempt lands
    <run>/citynav_<stamp>_<episode>_<pid>-<nonce>/
                                            the attempt's directory: what its
                                            compile, sweep and replay wrote

A row's ``status`` is ``ok``, ``crashed`` or ``infra`` (the rule is on
``benchmarks.citynav.run.record.infra_row``). An attempt killed before it
landed leaves no row, and is flown again.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import random
import threading
from pathlib import Path
from typing import Any

EPISODES_JSONL = "episodes.jsonl"

STATUS_OK = "ok"
STATUS_CRASHED = "crashed"
STATUS_INFRA = "infra"

# Threads within one owner serialize here; owners in other processes (workers
# sharing a root) serialize on the flock.
_append_lock = threading.Lock()


def strict(value: Any) -> Any:
    """``value`` with every non-finite float replaced by None
    (``Infinity``/``NaN`` are not JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(v) for v in value]
    return value


def append_row(root: Path, row: dict) -> None:
    """Append one attempt to the run's ledger, under an exclusive flock. A
    ledger cut mid-line by a killed writer gets a newline first, so this row
    reads whole."""
    line = json.dumps(strict(row), allow_nan=False, default=str)
    with _append_lock, (Path(root) / EPISODES_JSONL).open("ab+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            size = os.fstat(f.fileno()).st_size
            if size and os.pread(f.fileno(), 1, size - 1) != b"\n":
                f.write(b"\n")
            f.write((line + "\n").encode("utf-8"))
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def select_shard(indexed: list, *, seed: int, offset: int, limit: int) -> list:
    """The episode subset one shard flies, from ``list(enumerate(split_rows))``.

    The split is block-ordered, so it is shuffled by ``seed`` BEFORE
    ``offset`` and ``limit`` apply: a ``(seed, offset, limit)`` names the same
    episodes on every host, and shards sharing a seed carve disjoint slices.
    The input is the rows, not parsed ids, so a row that fails to parse
    cannot change the permutation.
    """
    picked = list(indexed)
    random.Random(seed).shuffle(picked)
    if offset > 0:
        picked = picked[offset:]
    if limit > 0:
        picked = picked[:limit]
    return picked
