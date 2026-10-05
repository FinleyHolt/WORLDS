#!/usr/bin/env python3
"""How close the replay's completed sensing legs end to the centres they were sent to.

The paper states it as: completed sensing legs end a median 1.44 m and at most
2.59 m from the requested centres, with altitude error below 1 m. A sensing leg
is the replay's flight from wherever the previous leg ended to one tour stop's
requested centre (``tour_xy``) and altitude (``tour_alts``). It COMPLETED when
the action budget did not cut it: it arrived within the flight model's arrival
tolerance, or the snap made no further progress before the budget ran out. A
leg the budget cut, and a leg the budget never let start, are counted and left
out of the distances.

Where each leg ended is the replay's own record, ``leg_end_poses`` in
``run/compliant_trajectory.json``; whether the budget cut the last leg the
walk started is read off ``walk_steps``, the actions the walk spent.

Usage:
  python -m benchmarks.citynav.analysis.leg_accuracy <root> [--episodes-of <root>]
"""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from benchmarks.citynav.analysis.replay import trajectory
from benchmarks.citynav.analysis.rows import load_attempts, scored_episode_ids


def legs(traj: dict, tol: float) -> list[dict]:
    """One record per tour stop: ``status`` (``completed``, ``cut``,
    ``not_started``), and for a flown leg the horizontal and altitude error at
    its end.

    ``leg_end_poses`` holds one pose per stop leg the walk started, then the
    commit leg's when the walk left budget to start it. Only the last stop leg
    started can be cut, and only when the walk spent the budget."""
    budget = int(traj["max_steps"])
    walk = int(traj["walk_steps"])
    ends = traj["leg_end_poses"]
    commit_started = bool(traj.get("descent_xy")) and walk < budget
    started = len(ends) - int(commit_started)
    out: list[dict] = []
    for i, (xy, alt) in enumerate(zip(traj.get("tour_xy") or [], traj.get("tour_alts") or [])):
        if i >= started:
            out.append({"status": "not_started"})
            continue
        x, y, z = ends[i]
        horizontal = math.dist((x, y), xy)
        cut = i == started - 1 and walk >= budget and horizontal > tol
        out.append({
            "status": "cut" if cut else "completed",
            "horizontal_m": horizontal,
            "altitude_m": abs(float(z) - float(alt)),
        })
    return out


def read(root: Path, cfg, only: set[str] | None = None) -> dict:
    """Every sensing leg over ``root``'s scored episodes with a recorded
    flight. ``cfg`` supplies the arrival tolerance the replay flew under."""
    picked, _ = load_attempts(root)
    if only is not None:
        picked = {eid: a for eid, a in picked.items() if eid in only}
    tol = float(cfg.flight_model.arrival_tol_m)
    out = {"episodes": 0, "completed": [], "cut": 0, "not_started": 0}
    for a in picked.values():
        if a.metrics.get("SR") is None:
            continue
        traj = trajectory(root, a.row.get("workdir") or "")
        if traj is None:
            continue
        out["episodes"] += 1
        for leg in legs(traj, tol):
            if leg["status"] == "completed":
                out["completed"].append((leg["horizontal_m"], leg["altitude_m"]))
            else:
                out[leg["status"]] += 1
    if not out["completed"]:
        raise SystemExit(f"{root}: no completed sensing leg to measure; refusing")
    return out


def render(root: Path, r: dict) -> None:
    done = r["completed"]
    h = [d for d, _ in done]
    z = [d for _, d in done]
    print(f"\n=== {root} ===")
    print(
        f"sensing legs over {r['episodes']} episodes with a recorded flight: "
        f"{len(done)} completed, {r['cut']} cut by the budget, "
        f"{r['not_started']} never started"
    )
    print(f"completed legs, distance from the requested centre: median {statistics.median(h):.2f} m, "
          f"max {max(h):.2f} m")
    print(f"completed legs, altitude error: median {statistics.median(z):.2f} m, max {max(z):.2f} m")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--config", default="configs/citynav.yaml",
                    help="the run config whose flight model the replay flew under")
    ap.add_argument("--episodes-of", type=Path, default=None,
                    help="restrict every root to the episodes this run root scores")
    args = ap.parse_args(argv)
    only = scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")

    from worlds.bench.run_citynav import _load_config

    cfg = _load_config(args.config)
    for root in args.roots:
        render(root, read(root, cfg, only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
