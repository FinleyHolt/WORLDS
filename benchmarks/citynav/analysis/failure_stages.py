#!/usr/bin/env python3
"""Where each miss was lost: one stage per scored episode, per arm.

Every scored episode of a ``worlds`` arm lands in exactly one stage, tested
in this order:

  success              ``SR`` = 1
  crashed              the attempt raised and landed as a scored failure
  preflight_abort      no commit and no flight (``run_report.is_preflight_abort``)
  no_commit            flown, and nothing committed (``rows.commits_nothing``)
  commit_after_motion  the committed point lies inside the ring
                       (``metrics.sr_pred`` = 1), chosen once motion had
                       ended: no leg flew to it (a bench row's replay records
                       no ``descent_xy`` in ``run/compliant_trajectory.json``;
                       a flight row did not end ``ended_by: commit``)
  budget_before_transit  the committed point lies inside the ring, and the
                       bench replay's walk spent the action budget before the
                       commit leg began (as ``trajectory_outcomes`` names it)
  navigation           the committed point lies inside the ring, a commit leg
                       flew to it, and the drone finished outside
  no_judge_record      no ``flight/judge/extension_<n>.json`` on disk
  judge_mis_selection  a candidate ranked at the LAST Judge pass lies inside
                       the ring, and the Judge or its ladder committed elsewhere
  lost_in_sweep        none at the last pass, but a retained Reasoner's
                       pre-flight ranking held one (its target binding's
                       candidates in ``compile/turn_0000/finalized/r<i>.json``,
                       read as the Judge reads a Reasoner with no runtime
                       ranking)
  ground_miss          no retained Reasoner's pre-flight candidate lies inside
                       the ring
  unresolved           no placed candidate lies inside the ring at the stage
                       tested, and one could not be placed

A miss is charged to the last place the target was still held. A candidate is
placed from any Judge pass's ``candidate_world_xy``, else, for a prior fid,
from the bake (``candidate_coverage.place_prior``); the ring is the manifest's
``success_radius_m``. A baseline arm has no pre-flight rankings and is refused,
as is a bench miss inside the ring with no replay record, and arms scored
against different rings.

Usage:
    python -m benchmarks.citynav.analysis.failure_stages <root> [<root> ...] [--episodes-of <root>] [--tiles DIR]
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.candidate_coverage import preflight_rankings, ranked_fids, ring_hit
from benchmarks.citynav.analysis.replay import TRAJECTORY, trajectory
from benchmarks.citynav.analysis.rows import is_crashed, pct
from benchmarks.citynav.analysis.run_report import is_preflight_abort, judge_passes
from benchmarks.citynav.paths import load_env

#: The stages, in print order, with their labels.
STAGES = (
    ("success", "success"),
    ("crashed", "crashed"),
    ("preflight_abort", "pre-flight abort"),
    ("no_commit", "no commit"),
    ("ground_miss", "ground miss"),
    ("lost_in_sweep", "lost in the sweep"),
    ("judge_mis_selection", "Judge mis-selection"),
    ("navigation", "navigation"),
    ("budget_before_transit", "budget before transit"),
    ("commit_after_motion", "commit after motion"),
    ("unresolved", "unresolved"),
    ("no_judge_record", "no Judge record"),
)


def stage(root: Path, a, tiles: Path, radius: float) -> str:
    """One scored episode's stage (module docstring)."""
    row = a.row
    if a.metrics.get("SR"):
        return "success"
    if is_crashed(row):
        return "crashed"
    if is_preflight_abort(a):
        return "preflight_abort"
    if _rows.commits_nothing(row):
        return "no_commit"
    if a.metrics.get("sr_pred"):
        if "ended_by" in a.metrics:  # a flight row: scored on the flown track, no replay
            return "navigation" if a.metrics["ended_by"] == "commit" else "commit_after_motion"
        traj = trajectory(root, str(row.get("workdir") or ""))
        if traj is None:
            raise SystemExit(f"{root}: {row.get('episode_id')} committed inside the ring but left no "
                             f"{TRAJECTORY}; whether a leg flew to it cannot be read. Refusing")
        if not traj.get("descent_xy"):
            return "commit_after_motion"
        if int(traj["walk_steps"]) >= int(traj["max_steps"]) and not traj["commit_reached"]:
            return "budget_before_transit"
        return "navigation"
    workdir = root / str(row.get("workdir") or "")
    records = []
    for _, path in judge_passes(workdir):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    if not records:
        return "no_judge_record"
    logged: dict = {}
    for record in records:
        logged.update({f: xy for f, xy in (record.get("candidate_world_xy") or {}).items() if xy})
    last = ring_hit(ranked_fids(records[-1].get("alive_reasoner_candidates")), logged, row, tiles, radius)
    if last == "covered":
        return "judge_mis_selection"
    initial = ring_hit(ranked_fids(preflight_rankings(workdir)), logged, row, tiles, radius)
    if initial == "covered":
        return "lost_in_sweep" if last == "uncovered" else "unresolved"
    return "ground_miss" if "unresolved" not in (last, initial) else "unresolved"


def read(root: Path, tiles: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """Every scored episode's stage over ``root`` (restricted to ``only``)."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    policy = (scored.manifest.get("method") or {}).get("policy")
    if policy != "worlds":
        raise SystemExit(f"{root}: policy {policy} has no pre-flight rankings to stage a miss by; refusing")
    radius = scored.require_ring_m()
    by_episode = {eid: stage(root, a, tiles, radius) for eid, a in sorted(scored.episodes.items())}
    stages = {key: 0 for key, _ in STAGES}
    for s in by_episode.values():
        stages[s] += 1
    return {"root": str(root), "selection": _rows.selection_line(scored), "ring_m": radius,
            "n": len(by_episode), "stages": stages, "by_episode": by_episode}


def read_roots(roots: list[Path], tiles: Path, only: set[str] | None = None, *,
               allow_partial: bool = False) -> list[dict]:
    reads = [read(root, tiles, only, allow_partial=allow_partial) for root in roots]
    rings = {r["ring_m"] for r in reads}
    if len(rings) > 1:
        raise SystemExit(f"the arms scored against different rings {sorted(rings)} m; refusing")
    return reads


def render(reads: list[dict]) -> None:
    for r in reads:
        print(f"{Path(r['root']).name}: {r['selection']}")
    print(f"stage of every scored episode, against the {reads[0]['ring_m']:g} m ring")
    print(f"  {'stage':<21} " + "  ".join(f"{Path(r['root']).name[:18]:>18}" for r in reads))
    for key, label in STAGES:
        print(f"  {label:<21} " + "  ".join(f"{pct(r['stages'][key], r['n']):>18}" for r in reads))


def main(argv: list[str] | None = None) -> int:
    load_env()
    from benchmarks.citynav import paths

    def add_args(ap):
        ap.add_argument("--tiles", type=Path, default=paths.tiles_dir(),
                        help="the bake prior fids are placed from (default: the runner's)")

    def show(reads, args, line):
        if line is not None:
            print(line)
        render(reads)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: read_roots(args.roots, args.tiles, only, allow_partial=args.allow_partial),
        show, roots_help="run roots, one per arm", add_args=add_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
