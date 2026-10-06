"""The replay: the recorded decisions flown as a discrete six-action flight.

Algorithm 1, lines 16-18: *replay all recorded sensing stops under κ; append
the commitment leg if committed before motion ended; terminate at budget B*,
and the pose reached is the one scored. Paper §IV-A, "Trajectory scoring":
a discrete executor replays every sensing stop in its original order, then
the commitment leg; each leg starts from the pose the executor reached on
the previous one; movement to observe and movement toward the target both
spend the action budget, and when it expires the pose actually reached is
scored. The executor's pose never feeds back to the model: the sweep
computed over teleported stops and recorded no trajectory.

:func:`synthesize_compliant_trajectory` flies the stops, then the commit
leg, on the six-action executor (:mod:`benchmarks.citynav.run.flight_model`)
under ``cfg.max_steps``, and writes ``run/compliant_trajectory.json``. Pure
kinematics: no perception and no model, so an offline reader re-flies a
run's recorded decisions under another budget through this same function
(``benchmarks.citynav.analysis.replay``).
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from benchmarks.citynav.run.flight_model import DiscreteFlightSimulator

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
    """Fly the recorded tour, then the commit leg, as the scored discrete
    flight; return the discrete step count.

    The sweep leaves only the commit
    (``state.belief_snapshot.confirmed_target_xy``, or its
    ``committed_descent_xy``) and the tour it flew, whose stops keep the
    poses their frames were rendered from. This replays them, from the start
    pose, as a deterministic six-action flight and leaves the flown track on
    ``state.visited_xy`` and the final pose on ``state.pose_xy``, which is
    what is scored.

    The replay flies every stop the Reasoners saw, in tour order, then the
    commit leg. Each leg is bounded by the full ``cfg.max_steps`` budget and
    nothing else: when the budget runs out mid-walk or mid-commit, the
    drone's final pose is wherever it stopped, and that pose is scored. The
    Reasoner rounds and the Judge read imagery at every stop, so the commit
    is credited only after the flight that reached those stops; no stop is
    dropped to pay for the commit leg, and no leg is priced ahead of flying.

    Final-leg altitude: the commit leg flies AT cruise altitude unless
    ``cfg.descend_to_land`` is set. The CityNav SR/NE protocol is 2D, so
    dropping altitude never changes the scored xy and only burns 22-60
    actions of the budget; ``descend_to_land: true`` is for a benchmark
    variant that needs the drone to physically descend, never for a
    paper-comparable run.
    """
    tour_wps, tour_alts, tour_fids = _tour_legs(feature_tour, cfg)
    descent_xy = _commit_xy(state.belief_snapshot)

    flight = _Replay(
        cfg=cfg, state=state, start_pose_xyh=start_pose_xyh, start_alt=start_alt
    )
    stops_reached = flight.fly_stops(tour_wps, tour_alts)
    walk_steps = flight.steps
    commit_reached = False
    if descent_xy is not None:
        commit_reached = flight.fly_commit_leg(descent_xy, cfg=cfg)

    _log_budget_cut(
        flight,
        descent_xy=descent_xy,
        stops_reached=stops_reached,
        n_stops=len(tour_wps),
        commit_reached=commit_reached,
    )
    pred_xy = (float(state.pose_xy[0]), float(state.pose_xy[1]))
    log.info(
        "COMPLIANT-PARALLEL trajectory (discrete 6-action): %d tour stops %s "
        "descent=%s frames=%d pred_xy=%s (budget=%d)",
        len(tour_fids),
        tour_fids,
        descent_xy,
        flight.steps,
        pred_xy,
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
            "pred_xy": list(pred_xy),
            "max_steps": int(cfg.max_steps),
            # How far the budget carried the flight: the stops the
            # walk arrived at within ``arrival_tol_m`` (a stop it
            # never started is not reached), and whether the commit
            # leg arrived within it of the commit. False with no
            # commit to fly to.
            "stops_reached": int(stops_reached),
            "commit_reached": bool(commit_reached),
            # The actions the walk over the stops spent, before
            # the commit leg; and ``[x, y, altitude_m]`` where
            # each leg the replay started ended.
            "walk_steps": int(walk_steps),
            "leg_end_poses": flight.leg_end_poses,
            # The pose the flight started from: xy, altitude, and heading
            # (upstream's start yaw, in degrees clockwise from north). A
            # re-fly starts there too.
            "start_xy": [float(start_pose_xyh[0]), float(start_pose_xyh[1])],
            "start_alt_m": float(start_alt),
            "start_heading_deg": float(start_pose_xyh[2]),
        }
    )
    return flight.steps


def _tour_legs(
    feature_tour: FeatureTour, cfg: RunConfig
) -> tuple[list[tuple[float, float]], list[float], list[str]]:
    """Each stop's xy, altitude (the config's cruise for a stop that names
    none) and id, in tour order."""
    tour_wps: list[tuple[float, float]] = []
    tour_alts: list[float] = []
    tour_fids: list[str] = []
    for vp in feature_tour.viewpoints:
        tour_wps.append((float(vp.xy[0]), float(vp.xy[1])))
        tour_alts.append(
            float(vp.altitude_m) if vp.altitude_m is not None else float(cfg.altitude_m)
        )
        tour_fids.append(str(vp.fid))
    return tour_wps, tour_alts, tour_fids


def _commit_xy(snap) -> tuple[float, float] | None:
    """Where the commit leg aims: the committed descent point, else the
    confirmed target; ``None`` with no commit."""
    descent_xy = None
    if snap is not None:
        committed = getattr(snap, "committed_descent_xy", None)
        confirmed = getattr(snap, "confirmed_target_xy", None)
        descent_xy = committed or confirmed
    if descent_xy is not None:
        descent_xy = (float(descent_xy[0]), float(descent_xy[1]))
    return descent_xy


class _Replay:
    """The discrete flight: the six-action simulator, the harness state it
    moves (reset to the start pose, the trajectory opening there), the
    actions spent, and where each leg ended."""

    def __init__(
        self,
        *,
        cfg: RunConfig,
        state: EpisodeState,
        start_pose_xyh: tuple[float, float, float],
        start_alt: float,
    ) -> None:
        self.max_frames = int(cfg.max_steps)
        # How close counts as arrived, read off the flight model rather than
        # restated.
        self.tol_m = float(cfg.flight_model.arrival_tol_m)
        self.sim = DiscreteFlightSimulator(
            cfg=cfg.flight_model,
            start_pose=start_pose_xyh,
            start_altitude_m=float(start_alt),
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
        # ``[x, y, altitude_m]`` where each leg the replay started ended:
        # the stops in tour order, then the commit leg.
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

    def fly_commit_leg(self, descent_xy: tuple[float, float], *, cfg: RunConfig) -> bool:
        """Algorithm 1, line 17: the leg to the commit, aimed at the commit
        itself, as upstream's executor steers at its goal
        (gsamllavanav/evaluate.py::move over teacher/algorithm/lookahead.py):
        the snap stops at the action lattice's nearest point to it. SR is 2D,
        so the leg stays at cruise unless ``descend_to_land`` is set (no
        vertical budget spent for zero scoring benefit). Returns whether it
        arrived."""
        commit_alt = (
            float(cfg.landing_altitude_m)
            if cfg.descend_to_land
            else float(self.state.altitude_m)
        )
        started = self.steps < self.max_frames
        commit_reached = self.drive_to(descent_xy, altitude_m=commit_alt)
        if started:
            self.leg_end()
        return commit_reached

    def drain(self) -> None:
        """Fly out the queued actions until the budget is spent."""
        state = self.state
        while self.steps < self.max_frames and self.sim.has_pending_target():
            fp = next(self.sim)
            if fp.frame_idx >= self.max_frames:
                break
            state.pose_xy = (float(fp.x), float(fp.y))
            state.heading_deg = float(fp.heading_deg)
            if fp.altitude_m is not None:
                state.altitude_m = float(fp.altitude_m)
            state.record_visit()
            self.steps = fp.frame_idx + 1

    def short_of(self, target_xy: tuple[float, float]) -> float:
        """The drone's distance from ``target_xy``."""
        return math.hypot(
            float(self.state.pose_xy[0]) - target_xy[0],
            float(self.state.pose_xy[1]) - target_xy[1],
        )

    def drive_to(self, target_xy: tuple[float, float], *, altitude_m: float) -> bool:
        """Fly to one point, re-snapping from the pose actually reached, until
        the drone is within one arrival tolerance of it, the snap yields no
        progress, or the budget is spent. A stop already under the drone still
        snaps once, so its altitude leg is flown and paid for: a tour can
        revisit one xy at two altitudes. Returns True on arrival."""
        while self.steps < self.max_frames:
            self.sim.set_next_target(target_xy, altitude_m=altitude_m)
            if not self.sim.has_pending_target():
                break  # the snap yields no actions: already there, at altitude
            before = self.steps
            self.drain()
            if self.steps == before or self.short_of(target_xy) <= self.tol_m:
                break  # no progress from here, or arrived
        return self.short_of(target_xy) <= self.tol_m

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
    """``run/compliant_trajectory.json`` under the attempt's directory
    (``SEARCH_COMPILE_WORKDIR``); nothing without one, which is how an
    offline re-fly runs."""
    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    if workdir_env:
        try:
            run_dir = Path(workdir_env) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "compliant_trajectory.json").write_text(json.dumps(record, indent=2))
        except OSError as exc:
            log.warning("compliant_trajectory.json write failed: %s", exc)
