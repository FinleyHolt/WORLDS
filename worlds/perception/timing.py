"""Lightweight per-stage timing helpers for perception workflows."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Any, Iterator

_ENV = "SEARCH_PROFILE_PATH"


def _path() -> str | None:
    return os.environ.get(_ENV) or None


def record(name: str, dt_s: float, **fields: Any) -> None:
    """Append one timing record. Silent no-op when ``SEARCH_PROFILE_PATH`` is unset."""
    path = _path()
    if not path:
        return
    payload: dict[str, Any] = {
        "ts": time.time(),
        "pid": os.getpid(),
        "name": name,
        "dt_s": float(dt_s),
    }
    if fields:
        payload.update(fields)
    line = json.dumps(payload, separators=(",", ":")) + "\n"
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        pass


@contextmanager
def Timer(name: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Record elapsed time for a block when profiling is enabled."""
    extras: dict[str, Any] = dict(fields)
    if not _path():
        yield extras
        return
    t0 = time.perf_counter()
    try:
        yield extras
    finally:
        record(name, time.perf_counter() - t0, **extras)


def reasoner_tag(workdir: str | os.PathLike) -> str | None:
    """Extract a label like ``h2`` from a path containing a reasoner segment."""
    parts = str(workdir).split(os.sep)
    for p in parts:
        if len(p) >= 2 and p[0] == "r" and p[1:].isdigit():
            return p
    return None
