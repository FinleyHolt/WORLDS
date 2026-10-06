"""The run's ledger.

    <run>/episodes.jsonl                    one line per ATTEMPT, appended by the
                                            run-root owner (the batch loop, the
                                            flight harness) when the attempt lands
    <run>/citynav_<stamp>_<episode>_<pid>-<nonce>/
                                            the attempt's directory: what its
                                            compile, sweep and replay wrote

A row's ``status`` is ``ok`` (scored), ``crashed`` (the method raised: a
scored zero carrying its ``error`` and ``traceback``) or ``infra`` (the
attempt never got a fair run: no metrics, re-queued; ``record.infra_row``).
An attempt killed before it landed leaves no row, and is flown again.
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
    """``value`` with every non-finite float replaced by None.

    The rows are a dataset other people read with whatever parser they have,
    and ``Infinity``/``NaN`` are Python's JSON dialect, not JSON. Absent is
    what an unbounded value means to a reader anyway.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(v) for v in value]
    return value


def append_row(root: Path, row: dict) -> None:
    """Append one attempt to the run's ledger, under an exclusive flock.

    A writer killed mid-append leaves a cut last line with no newline; the
    next row would glue onto it and be lost with it. So, under the lock, a
    ledger that does not end in a newline gets one first: the cut line stays
    undecodable (the readers count it) and this row reads whole.
    """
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


def write_json_atomic(path: Path, payload: dict) -> None:
    """``payload`` as JSON at ``path``, whole or not at all: written to a
    temporary file beside it, flushed to disk, then renamed into place. A
    failure raises."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def select_shard(indexed: list, *, seed: int, offset: int, limit: int) -> list:
    """The episode subset one shard flies, from ``list(enumerate(split_rows))``.

    The split is enumerated block-ordered, so walking it in order front-loads
    ``birmingham_block_0`` and any partial run is a block-0 sample rather than a
    representative one. The list is therefore shuffled by ``seed`` BEFORE
    ``offset`` and ``limit`` are applied, so a given ``(seed, offset, limit)``
    names the identical episodes wherever it runs, and two sites sharing a seed
    carve disjoint slices of one fixed subset.

    ONE definition, because two shards of one run have to agree on what they
    each own: every ``benchmarks.citynav.run.cli`` shard calls this on the
    same list, so a ``(seed, offset, limit)`` names the same episodes on every
    host. Shuffling a list of parsed ids instead of the enumerated rows is a
    DIFFERENT permutation whenever one row fails to parse, which is why the
    input is the rows.
    """
    picked = list(indexed)
    random.Random(seed).shuffle(picked)
    if offset > 0:
        picked = picked[offset:]
    if limit > 0:
        picked = picked[:limit]
    return picked
