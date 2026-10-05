"""The commit of an episode on disk: ``<workdir>/flight/commit_decision.json``.

One artefact, whichever tier answered. The search loop overwrites it at
every pass through the Judge (the per-pass audit copies live under
``flight/judge/``), a baseline policy writes it once, and every ledger row
reads it back (``benchmarks.citynav.run_benchmark.record.read_commit``), as
do the flight harness and the analysis readers. The payload's ``decision``
carries:

* ``target_fid``: the graph object committed; absent or empty means no
  commit.
* ``world_xy_resolved``: ``[x, y]`` where the fid grounds, ``None`` when
  nothing resolves.
* ``fallback``: the deterministic tier that answered; absent when the
  Judge answered for itself.
* ``commit_path``: ``fallback`` verbatim, else ``judge``. The row's
  ``commit_path`` is this value, and ``run_report`` histograms it beside
  SR.
* ``rationale``, ``runner_up_fid``: the Judge's own words, when given.

A flown mission's decision also carries ``ended_by`` and ``flights_flown``,
stamped by ``benchmarks.flight.harness.FlightHarness.end``; the bench leaves
them absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The Judge answering for itself. Every other value is a fallback tier's own
#: ``fallback`` string, so the histogram names the mechanism, not a rank.
COMMIT_PATH_JUDGE = "judge"
#: No commit reached disk: the episode ended with no target. An honest zero.
COMMIT_PATH_NONE = "none"
#: The method raised before the episode was scored: whatever reached disk,
#: no commit is credited, and the row is a scored zero.
COMMIT_PATH_CRASH = "crash"


def commit_decision_path(workdir: Path | str) -> Path:
    return Path(workdir) / "flight" / "commit_decision.json"


def stamp_commit_path(decision: dict[str, Any]) -> dict[str, Any]:
    """Name the mechanism on the decision itself, and make ``world_xy_resolved`` present."""
    decision["commit_path"] = str(decision.get("fallback") or "").strip() or COMMIT_PATH_JUDGE
    decision.setdefault("world_xy_resolved", None)
    return decision


def write_commit_decision(path: Path, payload: dict[str, Any]) -> None:
    """Atomic: a reader never sees a half-written decision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        json.dump(payload, fh, indent=2)
    tmp.replace(path)
