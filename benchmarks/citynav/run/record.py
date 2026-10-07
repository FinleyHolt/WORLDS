"""The runner's row: one episode's verdict in the ledger's shape.

The engine (:mod:`benchmarks.citynav.run.episode`) returns what it knows about the
episode -- the reached pose, the flown path, the metrics. This module turns that
into the row every reader takes: the ledger's own keys (``status``,
``workdir``, ``git_commit``) and the commit the episode made (``commit_fid``,
``commit_path``).

``commit_path`` names the tier that made the commit: the search loop stamps
it on the decision it writes to ``flight/commit_decision.json``
(``worlds.search.commit_decision``), and it is carried here verbatim. An episode with no decision on disk committed
nothing and reads ``none``, or the engine's own reason for it when its row
names one (``judge_lost_to_transport:none``, ``run/adjudicate.py``).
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

#: Tries a row write gets before the attempt is given up: the flight it
#: records is already paid for, and a stale NFS handle or a full disk freed a
#: moment later clears on its own. The waits between them grow by
#: ``LANDING_BACKOFF_S``.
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
    attempt's directory, created here.

    The stamp is the attempt's START, in UTC, and the readers order attempts of one
    episode by it (``analysis.rows.attempt_stamp`` parses the stamp off this
    name). The process id and a random nonce make it this attempt's alone:
    named to the second only, two attempts of one episode started in one
    second (two processes, a fast retry) would share a directory. It is
    created exclusively, so a retry is a new directory and never an
    overwrite.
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
    """``(commit_fid, commit_path)`` off this attempt's commit decision.

    Reads ``flight/commit_decision.json``, which the search loop writes at
    every commit, and takes ``decision.commit_path`` as the writer stamped
    it. No file, or a decision that is not a commit (``is_commit``), is no
    commit.
    """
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
    """The attempt that never got a fair run: excluded from SR, re-queued.

    What ``errors.is_infra_fault`` names (a CUDA/CuPy OOM, a host fault, a
    block that cannot load, a shared server's transient fault, a pre-flight
    compile the infrastructure failed), or a worker lost under the attempt;
    ``error`` names which. It
    carries no metrics, so no reader can score it, and ``status: infra`` is
    the one predicate both the driver and the readers ask. An episode the
    method raised on is never here: it lands scored, as ``crashed``.
    ``llm_usage`` is what the attempt's calls spent, when its runner knows.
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
