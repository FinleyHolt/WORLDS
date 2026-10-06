"""The replay: the recorded decisions flown as a discrete six-action flight.

The sweep computes over teleported stops and records no trajectory; this
module flies the scored one afterwards. :func:`synthesize_compliant_trajectory`
replays every stop the Reasoners saw, in tour order, then the commit leg, on
the six-action executor (:mod:`benchmarks.citynav.run.flight_model`) under the
action budget, and writes ``run/compliant_trajectory.json``. Pure kinematics:
no perception and no model, so an offline reader re-flies a run's recorded
decisions under another budget through this same function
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
    """Deterministic discrete-action replay for compliant-parallel mode.

    The Phase A-D parallel sweep produces ONLY the immutable commit
    (``state.belief_snapshot.confirmed_target_xy`` /
    ``locked_detection_id``). The tour is immutable post pre-flight
    compile and perception ran only at tour-stop anchors, so the
    determined route + committed target are order-independent: replaying
    the determined immutable tour viewpoint order + the committed
    descent as a pure-kinematics discrete 6-action flight (no
    perception, no LLM) yields the genuine submittable
    ``state.visited_xy`` / ``pred_xy`` the serial-compliant path would
    have produced. ``eval.py`` then derives fully CityNav-compliant
    OSR/SPL/NE unchanged.

    The replay flies every stop the reasoner saw, in tour order, then the
    commit leg. Each leg is bounded by the full ``cfg.max_steps`` budget and
    nothing else: when the budget runs out mid-walk or mid-commit, the
    drone's final pose is wherever it stopped, and that pose is scored. The
    reasoner rounds and the Judge read imagery at every stop, so the commit
    is credited only after the flight that reached those stops; no stop is
    dropped to pay for the commit leg, and no leg is priced ahead of flying.

    Reuses the serial path's machinery (``DiscreteFlightSimulator`` +
    ``snap_to_actions`` via ``set_next_target``).

    Final-leg altitude policy. The leg from the last tour stop to the
    committed centroid (``descent_xy``) flies AT cruise altitude by
    default -- ``cfg.descend_to_land``
    defaults to ``False`` because the CityNav SR/NE protocol is 2D (xy
    only), so dropping altitude never changes ``pred_xy``'s xy and only
    burns 22-60 actions of the budget. The drone's final ``z`` is
    whatever the cruise leg left it at; the final pose ``state.pose_xy``
    is the only quantity scored. Set ``descend_to_land: true`` only for
    a benchmark variant that needs the drone to physically descend; do
    NOT enable it for paper-comparable runs.

    Returns the discrete step count.
    """
    tour_wps: list[tuple[float, float]] = []
    tour_alts: list[float] = []
    tour_fids: list[str] = []
    for vp in feature_tour.viewpoints:
        tour_wps.append((float(vp.xy[0]), float(vp.xy[1])))
        tour_alts.append(
            float(vp.altitude_m) if vp.altitude_m is not None else float(cfg.altitude_m)
        )
        tour_fids.append(str(vp.fid))

    snap = state.belief_snapshot
    descent_xy = None
    if snap is not None:
        committed = getattr(snap, "committed_descent_xy", None)
        confirmed = getattr(snap, "confirmed_target_xy", None)
        descent_xy = committed or confirmed
    if descent_xy is not None:
        descent_xy = (float(descent_xy[0]), float(descent_xy[1]))

    max_frames = int(cfg.max_steps)
    # How close counts as arrived, read off the flight model rather than
    # restated.
    snap_xy_tol_m = float(cfg.flight_model.arrival_tol_m)

    synth_sim = DiscreteFlightSimulator(
        cfg=cfg.flight_model,
        start_pose=start_pose_xyh,
        start_altitude_m=float(start_alt),
    )
    state.visited_xy = []
    state.pose_xy = (float(start_pose_xyh[0]), float(start_pose_xyh[1]))
    state.heading_deg = float(start_pose_xyh[2])
    state.altitude_m = float(start_alt)
    # The trajectory opens at the start pose, before any action, as
    # upstream logs it (gsamllavanav/evaluate.py::run_episodes_batch): OSR
    # and SPL read the whole path from there.
    state.record_visit()
    steps = 0

    def _drain() -> None:
        """Fly out the queued actions until the budget is spent."""
        nonlocal steps
        while steps < max_frames and synth_sim.has_pending_target():
            fp = next(synth_sim)
            if fp.frame_idx >= max_frames:
                break
            state.pose_xy = (float(fp.x), float(fp.y))
            state.heading_deg = float(fp.heading_deg)
            if fp.altitude_m is not None:
                state.altitude_m = float(fp.altitude_m)
            state.record_visit()
            steps = fp.frame_idx + 1

    def _short_of(target_xy: tuple[float, float]) -> float:
        return math.hypot(
            float(state.pose_xy[0]) - target_xy[0],
            float(state.pose_xy[1]) - target_xy[1],
        )

    def _drive_to(target_xy: tuple[float, float], *, altitude_m: float) -> bool:
        """Fly to one point, re-snapping from the pose actually reached, until
        the drone is within one arrival tolerance of it, the snap yields no
        progress, or the budget is spent. A stop already under the drone still
        snaps once, so its altitude leg is flown and paid for: a tour can
        revisit one xy at two altitudes. Returns True on arrival."""
        while steps < max_frames:
            synth_sim.set_next_target(target_xy, altitude_m=altitude_m)
            if not synth_sim.has_pending_target():
                break  # the snap yields no actions: already there, at altitude
            before = steps
            _drain()
            if steps == before or _short_of(target_xy) <= snap_xy_tol_m:
                break  # no progress from here, or arrived
        return _short_of(target_xy) <= snap_xy_tol_m

    # Where each leg the replay started ended: the stops in tour order, then
    # the commit leg.
    leg_end_poses: list[list[float]] = []

    def _leg_end() -> None:
        leg_end_poses.append(
            [float(state.pose_xy[0]), float(state.pose_xy[1]), float(state.altitude_m)]
        )

    stops_reached = 0
    for wp, alt in zip(tour_wps, tour_alts):
        if steps >= max_frames:
            break  # a stop the walk never starts is not reached
        if _drive_to(wp, altitude_m=alt):
            stops_reached += 1
        _leg_end()
    walk_steps = steps

    commit_reached = False
    if descent_xy is not None:
        # SR is 2D: traverse to the committed centroid, but only drop to
        # landing altitude when descend_to_land is set. Otherwise stay at
        # cruise (no vertical budget spent for zero scoring benefit).
        commit_alt = (
            float(cfg.landing_altitude_m)
            if cfg.descend_to_land
            else float(state.altitude_m)
        )
        # The leg aims at the commit itself, as upstream's executor steers at
        # its goal (gsamllavanav/evaluate.py::move over
        # teacher/algorithm/lookahead.py): the snap stops at the action
        # lattice's nearest point to it.
        started = steps < max_frames
        commit_reached = _drive_to(descent_xy, altitude_m=commit_alt)
        if started:
            _leg_end()

    short_m = _short_of(descent_xy) if descent_xy is not None else float("nan")
    if stops_reached < len(tour_wps):
        log.warning(
            "replay budget: the walk reached %d/%d stops in %d/%d steps; the "
            "drone stands %.1f m short of the commit %s",
            stops_reached, len(tour_wps), steps, max_frames, short_m, descent_xy,
        )
    if descent_xy is not None and not commit_reached:
        log.warning(
            "replay budget: the commit leg ended %.1f m short of the commit %s "
            "at step %d/%d (%d/%d stops reached)",
            short_m, descent_xy, steps, max_frames, stops_reached, len(tour_wps),
        )

    pred_xy = (float(state.pose_xy[0]), float(state.pose_xy[1]))
    log.info(
        "COMPLIANT-PARALLEL trajectory (discrete 6-action): %d tour stops %s "
        "descent=%s frames=%d pred_xy=%s (budget=%d)",
        len(tour_fids),
        tour_fids,
        descent_xy,
        steps,
        pred_xy,
        int(max_frames),
    )

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    if workdir_env:
        try:
            run_dir = Path(workdir_env) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "compliant_trajectory.json").write_text(
                json.dumps(
                    {
                        "episode_id": episode.episode_id,
                        "tour_fids": tour_fids,
                        "tour_xy": tour_wps,
                        "tour_alts": tour_alts,
                        "descent_xy": descent_xy,
                        "n_steps": steps,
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
                        "leg_end_poses": leg_end_poses,
                    },
                    indent=2,
                )
            )
        except OSError as exc:
            log.warning("compliant_trajectory.json write failed: %s", exc)

    return steps
