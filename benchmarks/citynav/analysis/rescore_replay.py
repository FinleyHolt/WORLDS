#!/usr/bin/env python3
"""Re-fly a run's recorded tours and commits under the shipped replay; land the rows as a sibling root.

A row is scored on the pose the replay left the drone at, and the replay is
deterministic kinematics over what the run recorded: the tour it compiled and
the target the Judge committed (``run/compliant_trajectory.json``). So a tree
whose replay differs from the one the run flew re-flies every episode and
scores the pose ITS replay reaches, with no model, no tour compile, no examiner
and no judge. The rows land as a new root, so the run's own rows stay what they
were and the ledger holds both columns, each under the commit that scored it.

Output, ``output/hpc/rescored/<root name>/``:

  ``episodes.jsonl``      one row per picked attempt (``rows.pick_attempts``),
                          the replay-derived fields rewritten -- ``final_pos_xy``,
                          ``visited_xy``, ``pred_xy``, the metrics the native
                          scorer owns, ``steps_taken``, ``flew``, ``sr_pred`` --
                          and everything else carried verbatim
  ``<workdir>/``          a symlink to the attempt's directory in the run tree,
                          so a reader that opens an episode's artifacts finds them
  ``run_manifest.json``   the run's manifest with ``git_commit`` set to this
                          tree's HEAD, ``method`` carrying this tree's replay and
                          ``rescored_from`` naming the run and its commit; the
                          ledger column reads ``<this sha>:<root name>``

A picked attempt with no replay artifact is CARRIED: its row lands unchanged and
its number is the run's, not this tree's. A pre-flight abort is the honest case,
since it committed through no path and never flew, so there is nothing to
re-fly. Anything else is a row whose artifacts were not pulled, and carrying it
mixes two replays inside one column while every table still renders. That
refuses by default and names the episodes; ``--carry-unreplayable`` proceeds
anyway, and either way the manifest records what the root is made of. A run
copied back with its rows and logs but not its per-episode artifacts lands
here.

Self-check. The replay the runs flew reserved a commit leg and wrote whether
it cut the walk (``descent_starved``, ``descent_replans``) into each sidecar.
An episode the sidecar calls uncut, whose recorded track also passes within
arrival tolerance of every tour stop, was flown exactly as this tree's replay
flies it, so it must land on the recorded pose and step count. One that does
not was flown by kinematics this tree no longer ships (the grid compass
changed in ``31dfd1d``); it is re-flown all the same, and ``--max-mismatch``
bounds the share of such episodes, default 0.0. Every other episode is the
one this re-fly exists for, and is counted as ``dropped``.

Usage:
  python -m benchmarks.citynav.analysis.rescore_replay <root>... [--max-mismatch 0.05]
                                                               [--carry-unreplayable]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis.replay_at_budget import _episode_inputs, _refly
from benchmarks.citynav.analysis.rows import load_attempts
from benchmarks.citynav.analysis.run_report import _manifest
from benchmarks.citynav.run_manifest import REPLAY_METHOD
from worlds.search.commit_decision import COMMIT_PATH_NONE
from worlds.bench.eval import score_goal_prediction_citynav_native
from worlds.bench.run_citynav import _load_config

RESCORED = Path("output/hpc/rescored")
POSE_TOL_M = 0.5
TREE = Path(__file__).resolve().parents[3]


def _head(tree: Path) -> tuple[str, bool]:
    """This tree's commit and whether tracked files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tree, capture_output=True, text=True, check=True
        ).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def rescore_row(row: dict, traj: dict, start_xy, start_alt: float, cfg) -> dict:
    """The row as this tree's replay scores it, from the run's tour and commit.

    Mirrors the runner's own ``_finish_episode``: the flown frames are the
    trajectory, an empty flight records the start pose, and the predicted goal
    is the commit the row carries. A row that committed nothing carried its own
    final pose as the goal, byte for byte, and carries the re-flown pose the
    same way. The
    sidecar's ``descent_xy`` is not the test: a commit the Judge was forced to
    after the flight is on the row and not in the sidecar, and it stays.
    """
    steps, state = _refly(cfg, int(traj["max_steps"]), traj, start_xy, start_alt)
    if not state.visited_xy:
        state.record_visit()
    pose = (float(state.pose_xy[0]), float(state.pose_xy[1]))
    committed = list(row["pred_xy"]) != list(row["final_pos_xy"])
    pred = tuple(float(v) for v in row["pred_xy"]) if committed else pose
    target = (float(row["target_xy"][0]), float(row["target_xy"][1]))
    visited = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=pose,
        pred_xy=pred,
        target_xy=target,
        pos_trajectory=visited,
        pred_trajectory=[pred],
        success_dist_m=float(cfg.success_radius_m),
    )
    dists = [math.dist(p, target) for p in visited]
    metrics = {
        **row["metrics"],
        **scores,
        "steps_taken": steps,
        "min_dist_to_target_m": round(min(dists), 1),
        "frames_within_R20": sum(1 for d in dists if d <= 20.0),
        "frames_within_R200": sum(1 for d in dists if d <= 200.0),
    }
    return {
        **row,
        "metrics": metrics,
        "final_pos_xy": list(pose),
        "pred_xy": list(pred),
        "visited_xy": [list(p) for p in visited],
        "flew": bool(steps),
        "sr_pred": scores["sr_pred_to_goal"],
    }


def rescore(root: Path, out: Path, cfg, max_mismatch: float = 0.0,
            carry_unreplayable: bool = False) -> dict:
    """Re-fly every picked attempt of ``root`` into ``out``; the counts.

    Refuses when a row that FLEW carries no replay artifact, because carrying
    it lands a reserve-era score inside a column the table presents as one
    replay's, and nothing downstream can see the mixture.
    """
    if out.exists():
        raise SystemExit(f"{out} exists; remove it to rescore {root} again")
    attempts, _ = load_attempts(root)
    if not attempts:
        raise SystemExit(f"{root}: no attempts to rescore")

    rows: list[tuple[dict, Path | None]] = []
    c: Counter = Counter(rows=0, replayed=0, carried=0, carried_aborts=0,
                         carried_unreplayable=0, stops_dropped=0, reproduced=0, mismatch=0)
    unreplayable: list[str] = []
    sr_run = sr_here = 0
    for e, a in attempts.items():
        row = dict(a.row)
        c["rows"] += 1
        base = a.source.parent if a.source else None
        wd = base / row["workdir"] if base and row.get("workdir") else None
        if wd is not None and wd.is_dir():
            row["workdir"] = wd.name
        else:
            wd = None
        found = _episode_inputs(base, a.row.get("workdir") or "", row) if base else None
        if found is None or not a.metrics or not traj_budget(found[0]):
            c["carried"] += 1
            if (a.row.get("commit_path") or "") == COMMIT_PATH_NONE:
                c["carried_aborts"] += 1
            else:
                c["carried_unreplayable"] += 1
                unreplayable.append(e)
            rows.append((row, wd))
            continue
        traj, start_xy, start_alt = found
        new = rescore_row(row, traj, start_xy, start_alt, cfg)
        if not walked_every_stop(a.row, traj, start_xy, float(cfg.flight_model.arrival_tol_m)):
            c["stops_dropped"] += 1
        elif (
            new["metrics"]["steps_taken"] == int(a.metrics.get("steps_taken") or -1)
            and math.dist(new["final_pos_xy"], a.row["final_pos_xy"]) <= POSE_TOL_M
        ):
            c["reproduced"] += 1
        else:
            c["mismatch"] += 1
        c["replayed"] += 1
        sr_run += int(a.metrics.get("SR") or 0)
        sr_here += int(new["metrics"]["SR"])
        rows.append((new, wd))

    if unreplayable and not carry_unreplayable:
        shown = "\n  ".join(sorted(unreplayable)[:20])
        more = f"\n  ... and {len(unreplayable) - 20} more" if len(unreplayable) > 20 else ""
        raise SystemExit(
            f"{root}: {len(unreplayable)} episodes FLEW but carry no replay artifact, so "
            f"their rows would keep a score this tree's replay did not produce and the "
            f"column would hold two replays at once:\n  {shown}{more}\n"
            f"Fetch their run/compliant_trajectory.json and compile/turn_0000/tour.json "
            f"(the pull verb takes rows and logs only), or pass --carry-unreplayable to "
            f"land the mixture deliberately."
        )

    walked = c["reproduced"] + c["mismatch"]
    share = c["mismatch"] / walked if walked else 0.0
    if share > max_mismatch:
        raise SystemExit(
            f"{root}: {c['mismatch']}/{walked} ({100 * share:.1f}%) of the episodes the run "
            f"flew without dropping a stop do not land on their recorded pose under this "
            f"tree's replay, above --max-mismatch {max_mismatch}. Refusing."
        )

    out.mkdir(parents=True)
    for row, wd in rows:
        if wd is not None:
            link = out / wd.name
            if link.exists() or link.is_symlink():
                raise SystemExit(f"{root}: two attempts share the workdir name {wd.name}")
            link.symlink_to(wd.resolve())
        episodes.append_row(out, row)

    manifest = dict(_manifest(root))
    sha, dirty = _head(TREE)
    manifest["rescored_from"] = {
        "root": str(root.resolve()),
        "run_id": manifest.get("run_id"),
        "git_commit": manifest.get("git_commit"),
    }
    manifest["rescored_ts"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # What the root is MADE OF, so a later reader can say whether a column is
    # one replay's work without re-walking every workdir.
    manifest["rescored_counts"] = {k: int(v) for k, v in sorted(c.items())}
    manifest["git_commit"], manifest["git_dirty"] = sha, dirty
    manifest["method"] = {
        k: v for k, v in (manifest.get("method") or {}).items() if k != "replay_reserve"
    } | dict(REPLAY_METHOD)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    return {**c, "sr_run": sr_run, "sr_here": sr_here, "out": str(out), "git_commit": sha}


def walked_every_stop(row: dict, traj: dict, start_xy, tol_m: float) -> bool:
    """Was the recorded flight the whole tour, by the sidecar's word and the
    track's?

    The sidecar's flags are the replay's own account of cutting the walk; the
    track passing within ``tol_m`` of every stop is the flight's. The start
    pose counts as passed: a stop the drone spawned on costs no frame, so the
    track alone would not show it.
    """
    if traj.get("descent_starved") or traj.get("descent_replans"):
        return False
    track = [tuple(start_xy), *(tuple(p) for p in row.get("visited_xy") or [])]
    return all(
        min(math.dist(p, tuple(stop)) for p in track) <= tol_m
        for stop in traj.get("tour_xy") or []
    )


def traj_budget(traj: dict) -> int:
    """The budget the run flew this episode at, off its own sidecar."""
    return int(traj.get("max_steps") or 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--config", default="configs/citynav.yaml")
    ap.add_argument("--max-mismatch", type=float, default=0.0)
    ap.add_argument(
        "--carry-unreplayable",
        action="store_true",
        help="land rows that flew but carry no replay artifact, keeping their run's own score",
    )
    ap.add_argument("--out-dir", type=Path, default=RESCORED)
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    cfg = _load_config(args.config)
    print(f"{'root':46} {'rows':>5} {'replayed':>8} {'carried':>7} {'dropped':>7} {'mismatch':>8} {'SR run':>7} {'SR here':>7}")
    print("dropped: episodes whose recorded replay dropped a stop; SR over the replayed episodes.")
    for root in args.roots:
        r = rescore(root, args.out_dir / root.name, cfg, args.max_mismatch,
                    args.carry_unreplayable)
        n = r["replayed"] or 1
        print(
            f"{root.name:46} {r['rows']:>5} {r['replayed']:>8} {r['carried']:>7} "
            f"{r['stops_dropped']:>7} {r['mismatch']:>8} {100 * r['sr_run'] / n:>6.1f}% "
            f"{100 * r['sr_here'] / n:>6.1f}%   -> {r['out']} @ {r['git_commit'][:7]}"
        )


if __name__ == "__main__":
    main()
