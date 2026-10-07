"""The replay's own record of an episode, and a re-fly of it under another budget.

``run/compliant_trajectory.json`` is what the shipped replay
(``benchmarks.citynav.run.replay.synthesize_compliant_trajectory``) wrote
when it scored the episode; every reader of the flight reads it through
:func:`trajectory`. The budget reaches only the replay, never the model, so
:func:`refly` re-flies a recorded tour under another budget by calling that
same function.
"""

from __future__ import annotations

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


#: What the replay records beyond the tour, the commit and the start pose,
#: which the readers of the flight take.
_FLIGHT_KEYS = ("max_steps", "n_steps", "walk_steps", "leg_end_poses", "commit_reached")


def trajectory(root: Path, workdir: str) -> dict | None:
    """The replay's record of one attempt, or ``None`` when the attempt left
    none (it never reached the replay). Refuses a record missing a key the
    flight readers take, naming the file."""
    tp = root / workdir / TRAJECTORY
    if not workdir or not tp.is_file():
        return None
    traj = json.loads(tp.read_text())
    missing = [k for k in _FLIGHT_KEYS if k not in traj]
    if missing:
        raise SystemExit(f"{tp}: no {', '.join(missing)}, which the replay records; not read")
    return traj


def refly(budget: int, traj: dict) -> tuple[int, ReplayState]:
    """Re-fly a recorded tour and commit at ``budget`` actions from the
    recorded start pose; returns the step count and the final state."""
    cfg = SimpleNamespace(max_steps=int(budget))
    state = ReplayState()
    descent = traj.get("descent_xy")
    state.belief_snapshot = SimpleNamespace(confirmed_target_xy=tuple(descent) if descent else None)
    legs = list(zip(
        traj.get("tour_xy") or [],
        traj.get("tour_alts") or [],
        traj.get("tour_fids") or [],
    ))
    viewpoints = [SimpleNamespace(xy=tuple(xy), altitude_m=alt, fid=fid) for xy, alt, fid in legs]
    # Unset, so the re-fly writes nothing into the run.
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
