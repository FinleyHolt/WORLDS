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

The trajectory records where the whole flight ended, not where each leg did,
so each leg's end is read by re-flying the first ``i`` stops with no commit leg
through ``analysis.replay``: the replay is sequential, so that state is the
state the full replay held when leg ``i`` ended. An episode whose full re-fly
does not reproduce its row's steps and final pose is excluded and counted, as
in ``replay_at_budget``.

Usage:
  python -m benchmarks.citynav.analysis.leg_accuracy <root> [--episodes-of <root>]
"""

from __future__ import annotations

import argparse
import logging
import math
import statistics
from pathlib import Path

from benchmarks.citynav.analysis.replay import episode_inputs, refly
from benchmarks.citynav.analysis.rows import load_attempts, scored_episode_ids


def legs(cfg, traj: dict, start_xy, start_alt: float) -> list[dict]:
    """One record per tour stop: ``status`` (``completed``, ``cut``,
    ``not_started``), and for a flown leg the horizontal and altitude error at
    its end."""
    budget = int(traj["max_steps"])
    tol = float(cfg.flight_model.arrival_tol_m)
    out: list[dict] = []
    steps_before = 0
    for i, (xy, alt) in enumerate(zip(traj.get("tour_xy") or [], traj.get("tour_alts") or [])):
        if steps_before >= budget:
            out.append({"status": "not_started"})
            continue
        steps, state = refly(cfg, budget, traj, start_xy, start_alt, stops=i + 1, commit=False)
        horizontal = math.dist(state.pose_xy, xy)
        cut = steps >= budget and horizontal > tol
        out.append({
            "status": "cut" if cut else "completed",
            "horizontal_m": horizontal,
            "altitude_m": abs(float(state.altitude_m) - float(alt)),
        })
        steps_before = steps
    return out


def read(root: Path, cfg, pose_tol: float = 0.5, only: set[str] | None = None) -> dict:
    """Every sensing leg over ``root``'s replayable scored episodes."""
    picked, _ = load_attempts(root)
    if only is not None:
        picked = {eid: a for eid, a in picked.items() if eid in only}
    out = {"episodes": 0, "excluded": 0, "completed": [], "cut": 0, "not_started": 0}
    for a in picked.values():
        if a.metrics.get("SR") is None:
            continue
        found = episode_inputs(root, a.row.get("workdir") or "", a.row)
        if found is None:
            continue
        traj, start_xy, start_alt = found
        steps, state = refly(cfg, int(traj["max_steps"]), traj, start_xy, start_alt)
        if (steps != int(a.metrics.get("steps_taken") or 0)
                or math.dist(state.pose_xy, a.row["final_pos_xy"]) > pose_tol):
            out["excluded"] += 1
            continue
        out["episodes"] += 1
        for leg in legs(cfg, traj, start_xy, start_alt):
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
        f"sensing legs over {r['episodes']} replayable episodes "
        f"({r['excluded']} excluded, not reproduced): {len(done)} completed, "
        f"{r['cut']} cut by the budget, {r['not_started']} never started"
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
                    help="the run config the replay re-flies under")
    ap.add_argument("--pose-tol", type=float, default=0.5)
    ap.add_argument("--episodes-of", type=Path, default=None,
                    help="restrict every root to the episodes this run root scores")
    args = ap.parse_args(argv)
    only = scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")

    from worlds.bench.run_citynav import _load_config

    logging.disable(logging.ERROR)  # the replay narrates every cut leg
    cfg = _load_config(args.config)
    for root in args.roots:
        render(root, read(root, cfg, args.pose_tol, only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
