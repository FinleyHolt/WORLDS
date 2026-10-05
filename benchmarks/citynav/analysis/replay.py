"""Re-fly one episode's recorded tour and commit through the shipped replay.

``max_steps`` reaches exactly one place in the flight path: the deterministic
kinematic replay ``worlds.bench.run_citynav._synthesize_compliant_trajectory``.
It never reaches the model, the tour compiler, the Examiner or the Judge. So a
reader can re-fly what a run recorded under another budget, or stop it after
any leg, without re-running anything expensive. This module CALLS the shipped
function rather than reimplementing it, so a re-fly cannot drift from the
replay that scored the run.

The replay is sequential: each leg starts from the pose the previous one
reached, and the state after leg ``i`` does not depend on the legs after it.
Re-flying the first ``i`` stops with no commit leg therefore reproduces the
pose the full replay held when leg ``i`` ended.

Inputs per episode, all persisted by the run:
  ``run/compliant_trajectory.json``   tour_xy, tour_alts, tour_fids, descent_xy,
                                      max_steps, n_steps, stops_reached,
                                      commit_reached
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

from worlds.bench.run_citynav import _synthesize_compliant_trajectory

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
    *,
    stops: int | None = None,
    commit: bool = True,
) -> tuple[int, ReplayState]:
    """Re-fly a recorded tour and commit at ``budget`` actions.

    ``stops`` keeps only the first ``stops`` tour stops and ``commit=False``
    drops the commit leg, so a caller can read the state at the end of any
    leg. Returns the step count and the replay's final state (pose, altitude,
    flown track)."""
    cfg = dataclasses.replace(cfg, max_steps=int(budget))
    state = ReplayState()
    descent = traj.get("descent_xy") if commit else None
    state.belief_snapshot = SimpleNamespace(
        committed_descent_xy=(tuple(descent) if descent else None),
        confirmed_target_xy=None,
    )
    legs = list(zip(
        traj.get("tour_xy") or [],
        traj.get("tour_alts") or [],
        traj.get("tour_fids") or [],
    ))
    if stops is not None:
        legs = legs[:stops]
    viewpoints = [SimpleNamespace(xy=tuple(xy), altitude_m=alt, fid=fid) for xy, alt, fid in legs]
    # The shipped replay writes its trajectory under SEARCH_COMPILE_WORKDIR
    # when that is set; a reader never writes into a run, so the re-fly runs
    # with it unset.
    workdir = os.environ.pop("SEARCH_COMPILE_WORKDIR", None)
    try:
        steps = _synthesize_compliant_trajectory(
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
