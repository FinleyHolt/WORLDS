"""The replay: the recorded decisions flown as a discrete six-action flight.

Algorithm 1, lines 16-18, and §IV-A, "Trajectory scoring": every recorded
sensing stop in tour order, then the commitment leg, each leg from the pose
the previous one reached, all under one action budget B; the pose reached
when it expires is scored. The executor's pose never feeds back to the
model. Pure kinematics, so ``benchmarks.citynav.analysis.replay`` re-flies a
run's recorded decisions under another budget through this same code.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from benchmarks.citynav.run.action_snap import (
    ARRIVAL_BOUND_M,
    ARRIVAL_TOL_M,
    Pose,
    apply_action,
    snap_to_actions,
)
from worlds.search.reasoning.workdir import write_json_atomic

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)


def synthesize_compliant_trajectory(
    *,
    cfg: RunConfig,
    state: EpisodeState,
    episode: CityNavEpisode,
    feature_tour: FeatureTour,
    start_pose_xyh: tuple[float, float, float],
    start_alt: float,
) -> int:
    """Fly the recorded tour, then the commit leg
    (``state.belief_snapshot.confirmed_target_xy``), under ``cfg.max_steps``;
    write ``run/compliant_trajectory.json`` and return the step count.

    The flown track lands on ``state.visited_xy`` and the scored pose on
    ``state.pose_xy``. No stop is dropped to pay for the commit leg. The
    commit leg holds the walk's altitude: SR and NE are 2D.
    """
    tour_wps, tour_alts, tour_fids = _tour_legs(feature_tour)
    descent_xy = _commit_xy(state.belief_snapshot)

    flight = _Replay(
        cfg=cfg, state=state, start_pose_xyh=start_pose_xyh, start_alt=start_alt
    )
    stops_reached = flight.fly_stops(tour_wps, tour_alts)
    walk_steps = flight.steps
    commit_reached = False
    if descent_xy is not None:
        commit_reached = flight.fly_commit_leg(descent_xy)

    _log_budget_cut(
        flight,
        descent_xy=descent_xy,
        stops_reached=stops_reached,
        n_stops=len(tour_wps),
        commit_reached=commit_reached,
    )
    log.info(
        "replay (discrete 6-action): %d tour stops %s commit=%s steps=%d final=%s (budget=%d)",
        len(tour_fids),
        tour_fids,
        descent_xy,
        flight.steps,
        (round(float(state.pose_xy[0]), 1), round(float(state.pose_xy[1]), 1)),
        int(flight.max_frames),
    )
    _write_trajectory(
        {
            "episode_id": episode.episode_id,
            "tour_fids": tour_fids,
            "tour_xy": tour_wps,
            "tour_alts": tour_alts,
            "descent_xy": descent_xy,
            "n_steps": flight.steps,
            "max_steps": int(cfg.max_steps),
            # Whether the commit leg arrived within ``ARRIVAL_BOUND_M`` of the
            # commit; False with no commit to fly to.
            "commit_reached": bool(commit_reached),
            # Actions spent before the commit leg; ``[x, y, altitude_m]``
            # where each leg ended.
            "walk_steps": int(walk_steps),
            "leg_end_poses": flight.leg_end_poses,
            # Heading in degrees clockwise from north (upstream's start yaw).
            "start_xy": [float(start_pose_xyh[0]), float(start_pose_xyh[1])],
            "start_alt_m": float(start_alt),
            "start_heading_deg": float(start_pose_xyh[2]),
        }
    )
    return flight.steps


def _tour_legs(
    feature_tour: FeatureTour,
) -> tuple[list[tuple[float, float]], list[float], list[str]]:
    """Each stop's xy, altitude and id, in tour order. Every stop carries
    the altitude its frame was rendered from (``perceive.place_stops``; a
    baseline names each stop's)."""
    tour_wps: list[tuple[float, float]] = []
    tour_alts: list[float] = []
    tour_fids: list[str] = []
    for vp in feature_tour.viewpoints:
        tour_wps.append((float(vp.xy[0]), float(vp.xy[1])))
        tour_alts.append(float(vp.altitude_m))
        tour_fids.append(str(vp.fid))
    return tour_wps, tour_alts, tour_fids


def _commit_xy(snap) -> tuple[float, float] | None:
    """Where the commit leg aims: the confirmed target; ``None`` with no
    commit."""
    confirmed = snap.confirmed_target_xy if snap is not None else None
    return (float(confirmed[0]), float(confirmed[1])) if confirmed is not None else None


class _Replay:
    """The discrete flight over CityNav's six actions
    (``action_snap.apply_action``): the pose, the harness state it moves,
    the actions spent, and where each leg ended."""

    def __init__(
        self,
        *,
        cfg: RunConfig,
        state: EpisodeState,
        start_pose_xyh: tuple[float, float, float],
        start_alt: float,
    ) -> None:
        self.max_frames = int(cfg.max_steps)
        self.pose = Pose(
            float(start_pose_xyh[0]), float(start_pose_xyh[1]), float(start_alt),
            float(start_pose_xyh[2]) % 360.0,
        )
        self.state = state
        state.visited_xy = []
        state.pose_xy = (float(start_pose_xyh[0]), float(start_pose_xyh[1]))
        state.heading_deg = float(start_pose_xyh[2])
        state.altitude_m = float(start_alt)
        # The trajectory opens at the start pose, before any action, as
        # upstream logs it (gsamllavanav/evaluate.py::run_episodes_batch): OSR
        # and SPL read the whole path from there.
        state.record_visit()
        self.steps = 0
        self.leg_end_poses: list[list[float]] = []

    def fly_stops(self, tour_wps: list[tuple[float, float]], tour_alts: list[float]) -> int:
        """Algorithm 1, line 16: every recorded stop, in tour order, until
        the budget is spent. Returns the stops reached; a stop the walk never
        starts is not reached."""
        stops_reached = 0
        for wp, alt in zip(tour_wps, tour_alts):
            if self.steps >= self.max_frames:
                break
            if self.drive_to(wp, altitude_m=alt):
                stops_reached += 1
            self.leg_end()
        return stops_reached

    def fly_commit_leg(self, descent_xy: tuple[float, float]) -> bool:
        """Algorithm 1, line 17: the leg to the commit, aimed at the commit
        itself, as upstream's executor steers at its goal
        (gsamllavanav/evaluate.py::move over teacher/algorithm/lookahead.py):
        the snap stops at the action lattice's nearest point to it. SR is 2D,
        so the leg holds the altitude the walk ended at. Returns whether it
        arrived."""
        started = self.steps < self.max_frames
        commit_reached = self.drive_to(descent_xy, altitude_m=float(self.state.altitude_m))
        if started:
            self.leg_end()
        return commit_reached

    def short_of(self, target_xy: tuple[float, float]) -> float:
        """The drone's distance from ``target_xy``."""
        return math.hypot(
            float(self.state.pose_xy[0]) - target_xy[0],
            float(self.state.pose_xy[1]) - target_xy[1],
        )

    def drive_to(self, target_xy: tuple[float, float], *, altitude_m: float) -> bool:
        """Fly to one point, re-snapping from the pose actually reached, until
        the drone is within ``ARRIVAL_TOL_M``, the snap yields no action, or
        the budget is spent. A stop already under the drone still snaps once,
        so its altitude change is paid for. Returns True within
        ``ARRIVAL_BOUND_M``, the action lattice's reach."""
        state = self.state
        while self.steps < self.max_frames:
            target = Pose(float(target_xy[0]), float(target_xy[1]), float(altitude_m), self.pose.heading_deg)
            actions = snap_to_actions(self.pose, target)[0]
            if not actions:
                break  # the snap yields no actions: already there, at altitude
            for action in actions[: self.max_frames - self.steps]:
                self.pose = pose = apply_action(self.pose, action)
                state.pose_xy = (float(pose.x), float(pose.y))
                state.heading_deg = float(pose.heading_deg)
                state.altitude_m = float(pose.altitude_m)
                state.record_visit()
                self.steps += 1
            if self.short_of(target_xy) <= ARRIVAL_TOL_M:
                break  # arrived
        return self.short_of(target_xy) <= ARRIVAL_BOUND_M

    def leg_end(self) -> None:
        """Record where the leg just flown ended."""
        self.leg_end_poses.append(
            [float(self.state.pose_xy[0]), float(self.state.pose_xy[1]), float(self.state.altitude_m)]
        )


def _log_budget_cut(
    flight: _Replay,
    *,
    descent_xy: tuple[float, float] | None,
    stops_reached: int,
    n_stops: int,
    commit_reached: bool,
) -> None:
    """Say so in the log when the budget cut the walk or the commit leg."""
    short_m = flight.short_of(descent_xy) if descent_xy is not None else float("nan")
    if stops_reached < n_stops:
        log.warning(
            "replay budget: the walk reached %d/%d stops in %d/%d steps; the "
            "drone stands %.1f m short of the commit %s",
            stops_reached, n_stops, flight.steps, flight.max_frames, short_m, descent_xy,
        )
    if descent_xy is not None and not commit_reached:
        log.warning(
            "replay budget: the commit leg ended %.1f m short of the commit %s "
            "at step %d/%d (%d/%d stops reached)",
            short_m, descent_xy, flight.steps, flight.max_frames, stops_reached, n_stops,
        )


def _write_trajectory(record: dict) -> None:
    """``run/compliant_trajectory.json`` under ``SEARCH_COMPILE_WORKDIR``,
    atomically; nothing without one (an offline re-fly)."""
    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    if workdir_env:
        write_json_atomic(Path(workdir_env) / "run" / "compliant_trajectory.json", record)
