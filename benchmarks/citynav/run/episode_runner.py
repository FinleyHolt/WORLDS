"""One episode, flown into its own attempt directory.

The batch loop (:mod:`benchmarks.citynav.run.cli`) mints the attempt
directory; this points both workdir handles at it, flies the episode and
lands its row.
"""

from __future__ import annotations

import os
from pathlib import Path

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import record
from benchmarks.citynav.run.episode import dispatch_one


def run_episode(
    row: dict,
    cfg,
    compiler,
    out_root: Path,
    *,
    workdir: Path,
    orig_idx: int = 0,
    idx: int = 0,
    total: int = 1,
) -> tuple[dict | None, str | None]:
    """Fly one episode; return ``(landed row, None)`` or ``(None, infra)``.

    Both workdir handles are set: the process-global ``SEARCH_COMPILE_WORKDIR``
    that the wire log and the search loop resolve their artifacts from, and the
    compiler's own sink, which captured a directory when it was built. Setting
    one and not the other writes this episode's artifacts into the previous
    episode's directory.

    ``None`` for the row is an attempt that never got a fair run -- an infra
    abort (CUDA/CuPy contention, a serve that died under the episode) --
    and ``infra`` names which
    (``dispatch_one``). It is excluded from SR and re-queued; never a
    scored zero. An episode the method raised on lands scored, as
    ``crashed``: the engine's row carries its traceback.
    """
    (workdir / "flight").mkdir(parents=True, exist_ok=True)
    os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
    if compiler is not None:
        compiler.workdir = workdir
    rec, infra = dispatch_one(
        row=row, orig_idx=orig_idx, idx=idx, total=total, compiler=compiler,
        cfg=cfg,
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
