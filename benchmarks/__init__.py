"""The ``benchmarks`` package root: which commit a run's code is.

The CityNav harness lives in ``benchmarks.citynav`` (row contract, scoring
seam, run manifest); the canonical SR readers in
``benchmarks.citynav.analysis``. This root holds only the git stamp the
manifest and every row carry (:func:`git_commit`, :func:`repo_provenance`).
"""

from __future__ import annotations

import functools
import pathlib
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def git_commit() -> str | None:
    """This checkout's HEAD commit, read once per process; ``None`` outside a
    git checkout. Never raises."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return None
    return commit.stdout.strip() if commit.returncode == 0 else None


def repo_provenance() -> dict:
    """This checkout's commit and whether its tree is dirty. Never raises."""
    out: dict = {"git_commit": git_commit(), "git_dirty": None}
    try:
        status = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if status.returncode == 0:
            out["git_dirty"] = bool(status.stdout.strip())
    except Exception:
        pass
    return out
