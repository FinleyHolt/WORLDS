"""The replay's own record of an episode, and a re-fly of it under another budget.

``run/compliant_trajectory.json`` is what the shipped replay
(``benchmarks.citynav.run.replay.synthesize_compliant_trajectory``) wrote when it
scored the episode: the tour it flew (``tour_xy``, ``tour_alts``,
``tour_fids``), the commit (``descent_xy``), the budget and the actions spent
(``max_steps``, ``n_steps``), the actions the walk over the stops spent
before the commit leg (``walk_steps``), where each leg it started ended
(``leg_end_poses``, ``[x, y, altitude_m]``: the stops in tour order, then the
commit leg), and whether the walk and the commit leg arrived
(``stops_reached``, ``commit_reached``). A reader of how the flight went reads
that record (:func:`trajectory`).

``max_steps`` reaches exactly one place in the flight path: that replay. It
never reaches the model, the tour compiler, the Examiner or the Judge. So a
reader can re-fly what a run recorded under another budget without re-running
anything expensive (:func:`refly`). This module CALLS the shipped function
rather than reimplementing it, so a re-fly cannot drift from the replay that
scored the run.

Inputs to a re-fly, all persisted by the run:
  ``run/compliant_trajectory.json``   the record above
  ``compile/turn_0000/tour.json``     start_xy and cruise altitude, when a tour
                                      was compiled; a baseline writes none
  the row                             start_xy
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

from benchmarks.citynav.run.replay import synthesize_compliant_trajectory

TRAJECTORY = Path("run") / "compliant_trajectory.json"


class ReplayState:
    """The replay's view of the drone: a pose it moves and a track it appends."""

    def __init__(self) -> None:
        self.pose_xy = (0.0, 0.0)
        self.heading_deg = 0.0
        self.altitude_m = 0.0
        self.visited_xy: list[tuple[float, float]] = []
        self.belief_snapshot: SimpleNamespace | None = None

    def record_visit(self) -> None:
        self.visited_xy.append((float(self.pose_xy[0]), float(self.pose_xy[1])))


#: What the replay records beyond the tour and the commit; a trajectory
#: without them was flown by an earlier runner, which no reader reads.
_FLIGHT_KEYS = ("max_steps", "n_steps", "walk_steps", "leg_end_poses", "commit_reached")


def trajectory(root: Path, workdir: str) -> dict | None:
    """The replay's record of one attempt, or ``None`` when the attempt left
    none (it never reached the replay). Refuses a record missing the keys the
    flight readers take, naming the file."""
    tp = root / workdir / TRAJECTORY
    if not workdir or not tp.is_file():
        return None
    traj = json.loads(tp.read_text())
    missing = [k for k in _FLIGHT_KEYS if k not in traj]
    if missing:
        raise SystemExit(f"{tp}: no {', '.join(missing)}; flown by an earlier runner, not read")
    return traj


def load_trajectory(root: Path, workdir: str) -> dict | None:
    """The replay's record for one episode, or ``None`` when the attempt left
    none (it never reached the replay)."""
    tp = root / workdir / TRAJECTORY
    if not workdir or not tp.is_file():
        return None
    return json.loads(tp.read_text())


def refly(cfg, budget: int, traj: dict) -> tuple[int, ReplayState]:
    """Re-fly a recorded tour and commit at ``budget`` actions, from the pose
    the replay records it started at (xy, altitude, heading). Returns the
    step count and the replay's final state (pose, altitude, flown track)."""
    cfg = dataclasses.replace(cfg, max_steps=int(budget))
    state = ReplayState()
    descent = traj.get("descent_xy")
    state.belief_snapshot = SimpleNamespace(
        committed_descent_xy=(tuple(descent) if descent else None),
        confirmed_target_xy=None,
    )
    legs = list(zip(
        traj.get("tour_xy") or [],
        traj.get("tour_alts") or [],
        traj.get("tour_fids") or [],
    ))
    viewpoints = [SimpleNamespace(xy=tuple(xy), altitude_m=alt, fid=fid) for xy, alt, fid in legs]
    # The shipped replay writes its trajectory under SEARCH_COMPILE_WORKDIR
    # when that is set; a reader never writes into a run, so the re-fly runs
    # with it unset.
    workdir = os.environ.pop("SEARCH_COMPILE_WORKDIR", None)
    try:
        steps = synthesize_compliant_trajectory(
            cfg=cfg,
            state=state,
            episode=SimpleNamespace(episode_id=traj.get("episode_id", "")),
            feature_tour=SimpleNamespace(viewpoints=viewpoints),
            start_pose_xyh=(*map(float, traj["start_xy"]), float(traj["start_heading_deg"])),
            start_alt=float(traj["start_alt_m"]),
        )
    finally:
        if workdir is not None:
            os.environ["SEARCH_COMPILE_WORKDIR"] = workdir
    return steps, state
