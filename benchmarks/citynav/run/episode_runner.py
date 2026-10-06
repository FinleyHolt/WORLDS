"""One episode, flown into its own attempt directory.

The batch loop (:mod:`benchmarks.citynav.run.cli`) flies each episode
through these four steps: mint the attempt directory, point BOTH workdir
handles at it, stream the pre-flight floor into it, land the row.
"""

from __future__ import annotations

import os
from pathlib import Path

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.dataset import parse_episode
from benchmarks.citynav.run import record
from benchmarks.citynav.run.episode import dispatch_one


def _land_floor(workdir: Path):
    """Where ``dispatch_one`` lands the pre-flight floor: ``episode.json``,
    as ``status: flying``, so a mid-flight SIGKILL leaves the compiler's
    pre-flight plan on disk instead of nothing. The landed row overwrites
    it, and no reader ever scores a ``flying`` row."""

    def land(row: dict) -> None:
        _episodes.write_episode_json(
            workdir, {**row, "status": _episodes.STATUS_FLYING, "workdir": str(workdir)}
        )

    return land


def run_episode(
    row: dict,
    cfg,
    objects_by_map: dict,
    compiler,
    out_root: Path,
    *,
    orig_idx: int = 0,
    idx: int = 0,
    total: int = 1,
    workdir: Path | None = None,
) -> tuple[dict | None, str | None]:
    """Fly one episode; return ``(landed row, None)`` or ``(None, infra)``.

    Both workdir handles are set: the process-global ``SEARCH_COMPILE_WORKDIR``
    that the wire log and the search loop resolve their artifacts from, and the
    compiler's own sink, which captured a directory when it was built. Setting
    one and not the other writes this episode's artifacts into the previous
    episode's directory.

    ``None`` for the row is an attempt that never got a fair run -- an infra
    abort (CUDA/CuPy contention, a serve that died under the episode) or an
    episode whose map carries no ground truth -- and ``infra`` names which
    (``dispatch_one``). It is excluded from SR and re-queued; never a
    scored zero. An episode the method raised on lands scored, as
    ``crashed``: the engine's row carries its traceback.
    """
    if workdir is None:
        episode_id = parse_episode(row, row_index=orig_idx).episode_id
        workdir = record.mint_workdir(out_root, episode_id)
    (workdir / "flight").mkdir(parents=True, exist_ok=True)
    os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
    if compiler is not None:
        compiler.workdir = workdir
    rec, infra = dispatch_one(
        row=row, orig_idx=orig_idx, idx=idx, total=total, compiler=compiler,
        objects_by_map=objects_by_map, cfg=cfg,
        provisional_sink=_land_floor(workdir),
    )
    if rec is None:
        return None, infra
    landed = record.write_attempt(
        rec,
        workdir=workdir,
        out_root=out_root,
        status=_episodes.STATUS_CRASHED if "traceback" in rec else _episodes.STATUS_OK,
    )
    return landed, None
