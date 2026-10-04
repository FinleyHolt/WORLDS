#!/usr/bin/env python3
"""SR at a different action budget, by re-flying the shipped replay.

``max_steps`` reaches exactly one place in the flight path: the deterministic
pure-kinematics replay ``_synthesize_compliant_trajectory``. It never reaches
the model, the tour compiler, the Examiner, or the Judge, and
``configs/citynav_100.yaml`` differs from ``configs/citynav.yaml`` by that one
line. So a shorter-budget arm re-runs nothing expensive: the tour and the
commit it would fly are the ones already on disk, and only the replay differs.

This module re-flies that replay at a chosen budget over each episode's
recorded tour and commit, and rings the pose it ends on. It CALLS the shipped
function rather than reimplementing it, so the budget arm cannot drift from the
one the runner would produce.

Self-check. Re-flying at the budget the run itself used must reproduce that
run's ``steps_taken`` and land within ``--pose-tol`` metres of its
``final_pos_xy``. An episode that does not reproduce was flown by a replay this
tree no longer ships, so its shorter-budget pose would be this tree's answer to
someone else's flight; it is excluded and counted, never silently re-flown.

``--max-mismatch`` is the share of such episodes the read tolerates, default
0.0: a run measured at this commit must reproduce exactly, and relaxing that for
an older run is an explicit, counted decision rather than a rounding. The grid
compass changed in ``31dfd1d``, so runs from before it do not fully reproduce.

Inputs per episode, all persisted by the run:
  ``run/compliant_trajectory.json``   tour_xy, tour_alts, tour_fids, descent_xy
  ``compile/turn_0000/tour.json``     start_xy and cruise altitude, when a tour
                                      was compiled; a baseline writes none
  the row                             start_xy, target_xy, steps_taken, final_pos_xy

Usage:
  python -m benchmarks.citynav.analysis.replay_at_budget <root>... --budget 100
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import json
import math
from pathlib import Path
from types import SimpleNamespace

from benchmarks.citynav.analysis.rows import load_attempts, scored_episode_ids
from worlds.bench.run_citynav import _load_config, _synthesize_compliant_trajectory

RING_M = 20.0


class _State:
    """The replay's view of the drone: a pose it moves and a track it appends."""

    def __init__(self) -> None:
        self.pose_xy = (0.0, 0.0)
        self.heading_deg = 0.0
        self.altitude_m = 0.0
        self.visited_xy: list[tuple[float, float]] = []
        self.belief_snapshot: SimpleNamespace | None = None

    def record_visit(self) -> None:
        self.visited_xy.append((float(self.pose_xy[0]), float(self.pose_xy[1])))


def _episode_inputs(root: Path, workdir: str, row: dict) -> tuple[dict, tuple, float] | None:
    """The trajectory, start pose and start altitude for one episode.

    Looks under the root and under a union's lanes. ``tour.json`` carries the
    compiled start pose and cruise altitude, but a baseline fills the seam
    without compiling a tour and writes none, so the start falls back to the
    row's ``start_xy`` and the first leg's altitude. A fallback that guesses
    wrong fails the self-check rather than shifting the number.
    """
    for base in [root, *sorted(root.glob("lane*"))]:
        tp = base / workdir / "run" / "compliant_trajectory.json"
        if not tp.is_file():
            continue
        traj = json.loads(tp.read_text())
        tour_p = base / workdir / "compile" / "turn_0000" / "tour.json"
        tour = json.loads(tour_p.read_text()) if tour_p.is_file() else {}
        start_xy = tour.get("start_xy") or row.get("start_xy")
        alts = traj.get("tour_alts") or []
        start_alt = tour.get("altitude_m")
        if start_alt is None and alts:
            start_alt = alts[0]
        if start_xy is None or start_alt is None:
            return None
        return traj, tuple(start_xy), float(start_alt)
    return None


def _refly(cfg, budget: int, traj: dict, start_xy, start_alt: float) -> tuple[int, _State]:
    """Re-fly one episode's recorded tour and commit at ``budget`` actions: the
    step count and the replay's final state (pose, flown track)."""
    cfg = dataclasses.replace(cfg, max_steps=int(budget))
    state = _State()
    state.belief_snapshot = SimpleNamespace(
        committed_descent_xy=(tuple(traj["descent_xy"]) if traj.get("descent_xy") else None),
        confirmed_target_xy=None,
    )
    viewpoints = [
        SimpleNamespace(xy=tuple(xy), altitude_m=alt, fid=fid)
        for xy, alt, fid in zip(
            traj.get("tour_xy") or [],
            traj.get("tour_alts") or [],
            traj.get("tour_fids") or [],
        )
    ]
    steps = _synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=SimpleNamespace(episode_id=traj.get("episode_id", "")),
        feature_tour=SimpleNamespace(viewpoints=viewpoints),
        start_pose_xyh=(float(start_xy[0]), float(start_xy[1]), 0.0),
        start_alt=float(start_alt),
    )
    return steps, state


def read(
    root: Path, budget: int, cfg, radius: float, pose_tol: float, max_mismatch: float = 0.0,
    only: set[str] | None = None,
) -> dict:
    """SR at ``budget`` over ``root``. ``only`` restricts it to those episodes,
    on the pick, so the shorter-budget column and the headline it sits beside
    cover one set."""
    attempts, _ = load_attempts(root)
    if only is not None:
        attempts = {eid: a for eid, a in attempts.items() if eid in only}
    n = checked = hit_b = sr = unreached = mismatch = sr_checked = 0
    no_flight = not_pulled = 0
    for a in attempts.values():
        if a.metrics.get("SR") is None:
            continue
        found = _episode_inputs(root, a.row.get("workdir") or "", a.row)
        if found is None:
            # A pre-flight abort committed through no path and never flew, so
            # it has no replay to re-fly. Anything else is simply not pulled.
            if (a.row.get("commit_path") or "") == "none":
                no_flight += 1
            else:
                not_pulled += 1
            continue
        traj, start_xy, start_alt = found
        n += 1
        sr += int(a.metrics["SR"])

        # Self-check: the run's own budget must reproduce the run, or the
        # episode is not this tree's to re-fly.
        own = int(traj.get("max_steps") or 0)
        steps, own_state = _refly(cfg, own, traj, start_xy, start_alt)
        pose = own_state.pose_xy
        if steps != int(a.metrics["steps_taken"]) or math.dist(pose, a.row["final_pos_xy"]) > pose_tol:
            mismatch += 1
            continue
        checked += 1
        sr_checked += int(a.metrics["SR"])

        pose_b = _refly(cfg, budget, traj, start_xy, start_alt)[1].pose_xy
        hit_b += int(math.dist(pose_b, a.row["target_xy"]) <= radius)
        # "Did the shorter budget deliver the drone to its own commit", in the
        # units that decide the score. The approach deliberately overshoots by
        # one arrival tolerance, so a tolerance-width test flags arrivals.
        commit = traj.get("descent_xy")
        if commit and math.dist(pose_b, commit) > radius:
            unreached += 1

    if not checked:
        raise SystemExit(f"{root}: no episode carries a replayable trajectory; refusing.")
    share = mismatch / (checked + mismatch)
    if share > max_mismatch:
        raise SystemExit(
            f"{root}: {mismatch}/{checked + mismatch} ({100 * share:.1f}%) of episodes do not "
            f"reproduce at their own budget, above --max-mismatch {max_mismatch}. These flew "
            f"under a replay this tree no longer ships. Refusing."
        )
    return {
        "root": root.name,
        "n": n,
        "sr": sr,
        "checked": checked,
        "sr_checked": sr_checked,
        "budget": hit_b,
        "unreached": unreached,
        "excluded": mismatch,
        "no_flight": no_flight,
        "not_pulled": not_pulled,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--config", default="configs/citynav.yaml")
    ap.add_argument("--radius", type=float, default=RING_M)
    ap.add_argument("--pose-tol", type=float, default=0.5)
    ap.add_argument(
        "--max-mismatch",
        type=float,
        default=0.0,
        help="share of non-reproducing episodes to tolerate and exclude (default 0.0)",
    )
    ap.add_argument(
        "--episodes-of",
        type=Path,
        default=None,
        help="restrict every root to the episodes this run root scores",
    )
    args = ap.parse_args()
    only = scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")

    # The replay narrates every truncation and every unreachable commit. A
    # shorter budget produces both by design, and the unreachable ones are
    # counted into the table rather than read from the log.
    logging.disable(logging.ERROR)

    cfg = _load_config(args.config)
    print(f"SR at {args.budget} actions, re-flying the shipped replay (ring {args.radius:.0f} m)")
    if only is not None:
        print(f"over the {len(only)} episodes {args.episodes_of} scores")
    print("SR and SR@budget are both over the episodes that reproduce, so the delta is one subset.")
    print(f"{'root':46} {'kept':>5} {'SR':>15} {'SR@' + str(args.budget):>15} {'delta':>7} {'unreached':>10} {'excluded':>9}")
    for root in args.roots:
        r = read(root, args.budget, cfg, args.radius, args.pose_tol, args.max_mismatch, only)
        c = r["checked"]
        pf, pb = 100 * r["sr_checked"] / c, 100 * r["budget"] / c
        print(
            f"{r['root'][:46]:46} {c:>5} {r['sr_checked']:>5} {pf:>8.1f}%"
            f" {r['budget']:>5} {pb:>8.1f}% {pb - pf:>+6.1f} {r['unreached']:>10} {r['excluded']:>9}"
        )


if __name__ == "__main__":
    main()
