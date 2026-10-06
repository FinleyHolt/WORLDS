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


def episode_inputs(root: Path, workdir: str, row: dict) -> tuple[dict, tuple, float] | None:
    """``(trajectory, start xy, start altitude)`` for one episode, or ``None``
    when the attempt left no trajectory (it never reached the replay).

    ``tour.json`` carries the compiled start pose and cruise altitude; a
    baseline fills the seam without compiling a tour and writes none, so the
    start falls back to the row's ``start_xy`` and the first leg's altitude. A
    fallback that guesses wrong fails a reader's self-check rather than
    shifting its number.
    """
    tp = root / workdir / TRAJECTORY
    if not workdir or not tp.is_file():
        return None
    traj = json.loads(tp.read_text())
    tour_p = root / workdir / "compile" / "turn_0000" / "tour.json"
    tour = json.loads(tour_p.read_text()) if tour_p.is_file() else {}
    start_xy = tour.get("start_xy") or row.get("start_xy")
    alts = traj.get("tour_alts") or []
    start_alt = tour.get("altitude_m")
    if start_alt is None and alts:
        start_alt = alts[0]
    if start_xy is None or start_alt is None:
        return None
    return traj, tuple(start_xy), float(start_alt)


def refly(
    cfg,
    budget: int,
    traj: dict,
    start_xy,
    start_alt: float,
) -> tuple[int, ReplayState]:
    """Re-fly a recorded tour and commit at ``budget`` actions. Returns the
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
            start_pose_xyh=(float(start_xy[0]), float(start_xy[1]), 0.0),
            start_alt=float(start_alt),
        )
    finally:
        if workdir is not None:
            os.environ["SEARCH_COMPILE_WORKDIR"] = workdir
    return steps, state
