"""The runner's row: one episode's verdict in the ledger's shape.

The engine (:mod:`benchmarks.citynav.run.episode`) returns what it knows about the
episode -- the poses, the flown path, the metrics. This module turns that into
the row every reader takes: the ledger's own keys (``status``, ``workdir``),
the commit the Judge made (``commit_fid``, ``commit_path``), and the
budget-free reading of that commit (``sr_pred``).

``commit_path`` is what the paper reports as the share of commits the Judge
made itself: the search loop stamps it on the decision it writes to
``flight/commit_decision.json`` (``worlds.search.commit_decision``), and it
is carried here verbatim. An episode with no decision on disk committed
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
from benchmarks.citynav import episodes, paths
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


_BOUNDS_CACHE: dict[str, list[float] | None] = {}


def block_bounds(map_name: str) -> list[float] | None:
    """``[x_min, y_min, x_max, y_max]`` for a block, off its baked ``_meta.json``.

    The row carries the extent its coordinates live in so an offline reader can
    place a pose without re-resolving the bake. Cached per block: one read per
    process, and a missing bake is a missing extent, never a guess.
    """
    if map_name not in _BOUNDS_CACHE:
        try:
            meta = json.loads(Path(f"{paths.tile_stem(map_name)}_meta.json").read_text())
            b = meta["bounds"]
            _BOUNDS_CACHE[map_name] = [
                float(b["x_min"]), float(b["y_min"]),
                float(b["x_max"]), float(b["y_max"]),
            ]
        except (OSError, ValueError, KeyError, TypeError):
            _BOUNDS_CACHE[map_name] = None
    return _BOUNDS_CACHE[map_name]


def ledger_row(rec: dict, *, workdir: Path, status: str) -> dict:
    """The engine's record as a ledger row.

    Adds what only this layer knows: the attempt's ``status`` and ``workdir``,
    the commit of the code that ran it (``git_commit``), the extent the coordinates live in, whether the drone flew, and the three
    commit keys. The metrics dict gains ``success_criterion`` and
    ``scoring_basis`` when the engine did not already stamp them, so every row
    says which mask produced its ``SR``.

    ``sr_pred`` is the commit's own correctness, budget or no budget -- the
    rebuttal's SR-infinity. It is its OWN key and is never ``SR``: ``SR`` is
    the drone's stop pose, and an agent that names the right object it cannot
    reach in budget scores 1 here and 0 there.
    """
    metrics = dict(rec.get("metrics") or {})
    metrics.setdefault("success_criterion", paths.SUCCESS_CRITERION)
    metrics.setdefault("scoring_basis", "final_pos_xy")
    if status == episodes.STATUS_CRASHED:
        # The scored pose is not a commit's, whatever reached disk.
        fid, commit_path = None, COMMIT_PATH_CRASH
    else:
        fid, commit_path = read_commit(workdir)
        if fid is None and rec.get("commit_path"):
            # Nothing committed, and the engine says why.
            commit_path = str(rec["commit_path"])
    row = {
        **rec,
        "metrics": metrics,
        "status": status,
        "git_commit": git_commit(),
        "workdir": str(workdir),
        "flew": bool(metrics.get("steps_taken")),
        "commit_fid": fid,
        "commit_path": commit_path,
        "sr_pred": metrics.get("sr_pred_to_goal"),
    }
    bounds = block_bounds(str(rec.get("map_name") or ""))
    if bounds is not None:
        row["bounds"] = bounds
    return row


def write_attempt(
    rec: dict, *, workdir: Path, out_root: Path | None, status: str
) -> dict:
    """Land one attempt: ``<workdir>/episode.json`` and one ledger line.

    ``workdir`` on the ledger row is relative to the ledger's own directory, so
    a run tree stays movable; ``episode.json`` keeps the absolute path this
    process wrote to.

    ``out_root=None`` writes only ``episode.json`` and appends no ledger line,
    for a caller that owns the ledger itself. Each write is tried again on
    an ``OSError`` (:func:`_land`).
    """
    row = ledger_row(rec, workdir=workdir, status=status)
    _land(lambda: episodes.write_episode_json(workdir, row), f"{workdir}/episode.json")
    if out_root is None:
        return row
    ledger = dict(row)
    try:
        ledger["workdir"] = str(Path(workdir).relative_to(out_root))
    except ValueError:
        pass
    _land(lambda: episodes.append_row(out_root, ledger), f"{out_root} ledger row")
    return ledger


def infra_row(
    episode_id: str, *, workdir: Path | None, out_root: Path, error: str,
    llm_usage: dict | None = None,
) -> dict:
    """The attempt that never got a fair run: excluded from SR, re-queued.

    A CUDA/CuPy contention OOM, a serve or segmenter outage, a pre-flight
    compile that failed on the infrastructure; ``error`` names which. It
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
