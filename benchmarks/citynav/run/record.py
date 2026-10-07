"""The runner's row: one attempt's record in the ledger's shape.

``commit_path`` names the tier that made the commit, as the search loop
stamped it in ``flight/commit_decision.json``. An episode with no decision
on disk reads ``none``, or the engine's own reason when its row names one
(``judge_lost_to_transport:none``, ``run/adjudicate.py``).
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from benchmarks import git_commit
from benchmarks.citynav import episodes
from worlds.search.commit_decision import (
    COMMIT_PATH_CRASH,
    COMMIT_PATH_NONE,
    commit_decision_path,
    is_commit,
)


log = logging.getLogger(__name__)

#: Tries a row write gets (a stale NFS handle clears on its own); the waits
#: between them grow by ``LANDING_BACKOFF_S``.
LANDING_ATTEMPTS = 3
LANDING_BACKOFF_S = 2.0


def _land(write: Callable[[], None], what: str) -> None:
    """``write()``, tried ``LANDING_ATTEMPTS`` times on an ``OSError``; the
    last one raises."""
    for attempt in range(1, LANDING_ATTEMPTS + 1):
        try:
            write()
            return
        except OSError as exc:
            if attempt == LANDING_ATTEMPTS:
                raise
            log.warning("landing %s failed (%s); try %d/%d in %.0fs",
                        what, exc, attempt + 1, LANDING_ATTEMPTS, LANDING_BACKOFF_S * attempt)
            time.sleep(LANDING_BACKOFF_S * attempt)


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def mint_workdir(root: Path, episode_id: str) -> Path:
    """``<root>/citynav_<YYYYmmdd_HHMMSS>_<slug>_<pid>-<nonce>``, this
    attempt's directory, created exclusively here.

    The stamp is the attempt's START in UTC, by which the readers order an
    episode's attempts (``analysis.rows.attempt_stamp``); the pid and nonce
    keep two attempts started in one second apart.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    while True:
        workdir = Path(root) / (
            f"citynav_{stamp}_{_slug(episode_id)[:40]}_{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        try:
            workdir.mkdir(parents=True)
        except FileExistsError:
            continue
        return workdir


def read_commit(workdir: Path) -> tuple[str | None, str]:
    """``(commit_fid, commit_path)`` off this attempt's
    ``flight/commit_decision.json``; no file, or a decision that is not a
    commit, is no commit."""
    try:
        payload = json.loads(commit_decision_path(workdir).read_text())
    except (OSError, ValueError):
        return None, COMMIT_PATH_NONE
    decision = payload.get("decision") or {}
    if not is_commit(decision):
        return None, COMMIT_PATH_NONE
    return str(decision["target_fid"]).strip(), str(decision["commit_path"])


def ledger_row(rec: dict, *, workdir: Path, status: str) -> dict:
    """The engine's record as a ledger row: the attempt's ``status`` and
    ``workdir``, the commit of the code that ran it (``git_commit``), and the
    commit the episode made (``commit_fid``, ``commit_path``)."""
    if status == episodes.STATUS_CRASHED:
        # The scored pose is not a commit's, whatever reached disk.
        fid, commit_path = None, COMMIT_PATH_CRASH
    else:
        fid, commit_path = read_commit(workdir)
        if fid is None and rec.get("commit_path"):
            # Nothing committed, and the engine says why.
            commit_path = str(rec["commit_path"])
    return {
        **rec,
        "status": status,
        "git_commit": git_commit(),
        "workdir": str(workdir),
        "commit_fid": fid,
        "commit_path": commit_path,
    }


def write_attempt(rec: dict, *, workdir: Path, out_root: Path, status: str) -> dict:
    """Land one attempt as one ledger line, its ``workdir`` relative to the
    ledger's own directory so a run tree stays movable. The append is tried
    again on an ``OSError`` (:func:`_land`)."""
    row = ledger_row(rec, workdir=workdir, status=status)
    try:
        row["workdir"] = str(Path(workdir).relative_to(out_root))
    except ValueError:
        pass
    _land(lambda: episodes.append_row(out_root, row), f"{out_root} ledger row")
    return row


def infra_row(
    episode_id: str, *, workdir: Path | None, out_root: Path, error: str,
    llm_usage: dict | None = None,
) -> dict:
    """Land the row of an attempt that never got a fair run.

    The infra-versus-scored rule, stated once here: an attempt is ``infra``
    when what it raised is ``errors.is_infra_fault`` (a CUDA/CuPy OOM, a host
    fault, a block that cannot load, a shared server's transient fault, a
    pre-flight compile the infrastructure failed) or its worker was lost;
    ``error`` names which. The row carries no metrics: the readers drop it
    from SR and a resume re-queues its episode. Anything else the method
    raises lands scored, as ``crashed``. ``llm_usage`` is what the attempt's
    calls spent, when its runner knows.
    """
    row = {
        "episode_id": episode_id,
        "status": episodes.STATUS_INFRA,
        "error": error,
        "git_commit": git_commit(),
    }
    if llm_usage is not None:
        row["llm_usage"] = llm_usage
    if workdir is not None:
        try:
            row["workdir"] = str(Path(workdir).relative_to(out_root))
        except ValueError:
            row["workdir"] = str(workdir)
    _land(lambda: episodes.append_row(out_root, row), f"{out_root} infra row")
    return row
