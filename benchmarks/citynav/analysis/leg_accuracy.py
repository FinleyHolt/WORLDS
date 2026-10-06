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
walk started is read off ``walk_steps``, the actions the walk spent. An
episode that never flew has no legs, and one the method raised on keeps
whatever legs its replay recorded; any other episode that flew and left no
trajectory is refused, never left out of the distances.

A run that scores fewer episodes than it selected is refused unless
``--allow-partial``. ``--json`` prints the counts and the two distance
summaries as JSON.

Usage:
  python -m benchmarks.citynav.analysis.leg_accuracy <root> [--episodes-of <root>]
"""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.replay import TRAJECTORY, trajectory
from benchmarks.citynav.paths import load_env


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


def read(root: Path, cfg, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """Every sensing leg over ``root``'s scored episodes with a recorded
    flight. ``cfg`` supplies the arrival tolerance the replay flew under."""
    tol = float(cfg.flight_model.arrival_tol_m)
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    out = {"selection": _rows.selection_line(scored),
           "episodes": 0, "completed": [], "cut": 0, "not_started": 0}
    for a in scored.episodes.values():
        traj = trajectory(root, a.row.get("workdir") or "")
        if traj is None:
            if int(a.metrics.get("steps_taken") or 0) > 0 and not _rows.is_crashed(a.row):
                raise SystemExit(f"{root}: {a.episode_id} flew but left no {TRAJECTORY}; "
                                 "its legs cannot be measured. Refusing")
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


def summary(root: Path, r: dict) -> dict:
    """The counts and the median and max of each error over the completed legs."""
    h = [d for d, _ in r["completed"]]
    z = [d for _, d in r["completed"]]
    return {
        "root": str(root),
        "selection": r["selection"],
        "episodes": r["episodes"],
        "completed": len(h),
        "cut": r["cut"],
        "not_started": r["not_started"],
        "horizontal_m": {"median": statistics.median(h), "max": max(h)},
        "altitude_m": {"median": statistics.median(z), "max": max(z)},
    }


def render(s: dict) -> None:
    print(f"\n=== {s['root']} ===")
    print(s["selection"])
    print(
        f"sensing legs over {s['episodes']} episodes with a recorded flight: "
        f"{s['completed']} completed, {s['cut']} cut by the budget, "
        f"{s['not_started']} never started"
    )
    h, z = s["horizontal_m"], s["altitude_m"]
    print(f"completed legs, distance from the requested centre: median {h['median']:.2f} m, "
          f"max {h['max']:.2f} m")
    print(f"completed legs, altitude error: median {z['median']:.2f} m, max {z['max']:.2f} m")


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--config", default="configs/citynav.yaml",
                    help="the run config whose flight model the replay flew under")
    _rows.add_episodes_of(ap)
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    only = _rows.episodes_of(args.episodes_of, allow_partial=args.allow_partial)

    from benchmarks.citynav.run.config import load_config

    cfg = load_config(args.config)
    summaries = [summary(root, read(root, cfg, only, allow_partial=args.allow_partial))
                 for root in args.roots]
    if args.json:
        _rows.print_json(summaries)
        return 0
    if only is not None:
        print(_rows.restriction_line(only, args.episodes_of))
    for s in summaries:
        render(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
