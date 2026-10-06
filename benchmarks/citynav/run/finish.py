"""The episode's row: the reached pose scored (Algorithm 1, line 18).

Algorithm 1, line 18: *terminate at budget B; score reached pose*. Paper
§IV-A, "Trajectory scoring": recorded decisions are scored with a discrete
executor that replays every sensing stop, then the commitment leg; if the
budget expires during sensing or final navigation, the pose actually reached
is scored. Success is the 20 m ring on that pose, as upstream
``gsamllavanav/evaluate.py`` scores it (:mod:`benchmarks.citynav.scoring`).

Every row an episode lands is built here, so every method the seam runs
lands the same keys:

- :func:`finish_episode`: a flown episode, scored on the replay's final
  pose (the ``pos_to_goal`` family, the headline SR) and on the committed
  target (``pred_to_goal``); shared with the baselines;
- :func:`preflight_abort_rec`: an episode the pre-flight left no stop, a
  failure on every success key at the start pose (§III-C: if no plan is
  valid, the episode aborts before flight);
- :func:`crashed_rec`: an episode the method raised on, a scored zero
  carrying its traceback, never left out of the denominator;
- :func:`provisional_rec`: the pre-flight floor written before takeoff,
  never scored.

:func:`stamp_engine_costs` adds the engine's own costs to its row.
"""

from __future__ import annotations

import logging
import math
import traceback
from typing import TYPE_CHECKING, Any

from benchmarks.citynav.run.pass_sweep import STOP_PHASES
from benchmarks.citynav.scoring import classify_referent, score_goal_prediction_citynav_native
from worlds.llm.http import episode_usage as _episode_usage

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)


def finish_episode(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    state: EpisodeState,
    steps_taken: int,
    phase_s: dict,
    compile_s: float,
) -> dict:
    """Score the flown episode and build its row.

    Shared by every method the seam runs: the replay pose, the commit, the
    ring, and the row keys are the harness's, so a baseline's row is the
    headline arm's row with a different policy behind it.
    """
    snap = state.belief_snapshot
    target_xy_world = (float(episode.target_xy[0]), float(episode.target_xy[1]))
    visited_dists = [
        math.hypot(float(p[0]) - target_xy_world[0], float(p[1]) - target_xy_world[1])
        for p in state.visited_xy
    ]
    min_dist_to_target = min(visited_dists) if visited_dists else float("inf")
    frames_within_R20 = sum(1 for d in visited_dists if d <= 20.0)
    frames_within_R200 = sum(1 for d in visited_dists if d <= 200.0)
    commit_step_for_log = snap.lock_step if snap is not None else None
    log.info(
        "EPISODE-END SA: episode=%s commit_step=%s commit_pose=%s "
        "min_dist_to_target=%.1fm frames_within_R20=%d frames_within_R200=%d "
        "frames_total=%d",
        episode.episode_id,
        str(commit_step_for_log),
        str((round(state.pose_xy[0], 1), round(state.pose_xy[1], 1)))
        if commit_step_for_log is not None
        else "None",
        min_dist_to_target,
        frames_within_R20,
        frames_within_R200,
        len(visited_dists),
    )

    # CityNav-compliant: pred_xy is the drone's actual pose at the
    # ``stop`` action, wherever the discrete-action trajectory
    # (compliant-parallel synthesis) physically left the drone. Success
    # is measured at the agent's stop pose exactly as the CityNav paper
    # specifies.
    pred_xy = state.pose_xy

    # CityNav's *_pred_to_goal family scores the model's PREDICTED GOAL =
    # the committed target (snap.confirmed_target_xy), distinct from the
    # drone's final stop pose (``pred_xy`` above). The record carries both:
    # ``pred_xy`` is the commit and ``final_pos_xy`` is the stop pose, so
    # dist(record.pred_xy, target) == metrics.ne_pred_to_goal holds.
    final_pos_xy = pred_xy
    _pred_goal_xy = (
        (float(snap.confirmed_target_xy[0]), float(snap.confirmed_target_xy[1]))
        if snap is not None and snap.confirmed_target_xy is not None
        else final_pos_xy
    )

    agent_traj = [(float(p[0]), float(p[1])) for p in state.visited_xy]
    # Upstream gsamllavanav/evaluate.py parity: 2D NE/SR/OSR with both
    # pos_to_goal (final agent pose) and pred_to_goal (committed predicted
    # target) families; no SPL upstream.
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=final_pos_xy,
        pred_xy=_pred_goal_xy,
        target_xy=episode.target_xy,
        pos_trajectory=agent_traj,
        pred_trajectory=[_pred_goal_xy],
        success_dist_m=cfg.success_radius_m,
    )
    # The record's pred_xy is the committed target (the predicted goal
    # ne_pred/sr_pred are scored from), not the stop pose.
    record_pred_xy = _pred_goal_xy
    _ne_pred = scores.get("ne_pred_to_goal")
    if _ne_pred is not None:
        _inv = math.hypot(
            record_pred_xy[0] - episode.target_xy[0],
            record_pred_xy[1] - episode.target_xy[1],
        )
        if abs(_inv - _ne_pred) > 0.5:
            log.error(
                "pred_xy invariant violated for %s: "
                "dist(pred_xy,target)=%.2f != ne_pred_to_goal=%.2f",
                episode.episode_id,
                _inv,
                _ne_pred,
            )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = steps_taken
    scores["compile_s"] = round(compile_s, 2)
    scores["phase_s"] = phase_s
    scores["detected_nodes"] = sum(
        1 for n in state.graph.nodes.values() if n.provenance == "detected"
    )
    # commit_step: the policy's own step at its commit (a baseline's; the
    # engine commits after its sweep, at step 0).
    scores["commit_step"] = snap.lock_step if snap is not None else None
    scores["commit_fired"] = bool(snap is not None and snap.lock_step is not None)
    scores["min_dist_to_target_m"] = round(min_dist_to_target, 1)
    scores["frames_within_R20"] = frames_within_R20
    scores["frames_within_R200"] = frames_within_R200

    rec: dict[str, Any] = {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(record_pred_xy),
        "final_pos_xy": list(final_pos_xy),
        "visited_xy": [list(p) for p in state.visited_xy],
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
    }

    return rec


def preflight_abort_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    reason: str,
    compile_s: float,
    reasoners_lost_to_transport: int = 0,
) -> dict:
    """The row of an episode that aborted before takeoff (``reason``: why
    the pre-flight left no stop): a scored failure at the start pose.

    The compile the episode spent is on the row like any other's: its wall
    (``compile_s``), its tokens, and the Reasoners the transport lost in it.
    """
    # No committed target (all reasoners broken / no resolvable
    # tour) means the drone never takes off. Record a scored
    # FAILURE (SR_pred=SR_pos=0, NE=start->target) instead of
    # returning None, so every completed episode carries metrics
    # and downstream scoring never has to treat a legitimate
    # no-commit failure as missing/None.
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    track = [start]
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=start,
        pred_xy=start,
        target_xy=episode.target_xy,
        pos_trajectory=track,
        pred_trajectory=[start],
        success_dist_m=cfg.success_radius_m,
    )
    # No target was committed and the drone never flew: the episode
    # fails on every success key, headline and family alike
    # (start-near-target would otherwise score a spurious hit), while
    # NE stays the honest start->target distance.
    for key in (
        "SR", "OSR", "sr_pos_to_goal", "sr_pred_to_goal",
        "osr_pos_to_goal", "osr_pred_to_goal",
    ):
        scores[key] = 0
    scores["spl_pos"] = 0.0
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = 0
    scores["compile_s"] = round(compile_s, 2)
    scores["phase_s"] = dict.fromkeys(STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    scores["min_dist_to_target_m"] = round(
        scores.get("ne_pos_to_goal", 0.0), 1
    )
    scores["frames_within_R20"] = 0
    scores["frames_within_R200"] = 0
    scores["no_tour_reason"] = reason
    scores["reasoners_lost_to_transport"] = int(reasoners_lost_to_transport)
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(start),
        "final_pos_xy": list(start),
        "visited_xy": [list(p) for p in track],
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
    }


def crashed_rec(
    *,
    cfg: RunConfig,
    episode: CityNavEpisode,
    exc: BaseException,
    flown: list[tuple[float, float]],
    wall_s: float,
) -> dict:
    """The row of an episode the method raised on: a scored failure.

    SR and SPL are 0, and no commit is credited. ``flown`` is the replay's
    track when the replay ran before the raise; OSR reads it, and with
    nothing flown the drone stands at its start and OSR is 0, as for a
    pre-flight abort. The error and its traceback ride on the row, beside
    the wall and the tokens spent until the raise.
    """
    start = (float(episode.start_xy[0]), float(episode.start_xy[1]))
    track = [(float(p[0]), float(p[1])) for p in flown] or [start]
    final = track[-1]
    scores = score_goal_prediction_citynav_native(
        final_pos_xy=final,
        pred_xy=final,
        target_xy=episode.target_xy,
        pos_trajectory=track,
        pred_trajectory=[final],
        success_dist_m=cfg.success_radius_m,
    )
    zeroed = ["SR", "sr_pos_to_goal", "sr_pred_to_goal", "osr_pred_to_goal"]
    if not flown:
        zeroed += ["OSR", "osr_pos_to_goal"]
    for key in zeroed:
        scores[key] = 0
    scores["spl_pos"] = 0.0
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = max(0, len(flown) - 1)
    scores["compile_s"] = round(wall_s, 2)
    scores["phase_s"] = dict.fromkeys(STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(final),
        "final_pos_xy": list(final),
        "visited_xy": [list(p) for p in track],
        "metrics": scores,
        "llm_usage": _episode_usage(clear=True),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": "".join(traceback.format_exception(exc)),
    }


def provisional_rec(
    *,
    episode: CityNavEpisode,
    cfg: RunConfig,
    feature_tour: FeatureTour,
    start_xy: tuple[float, float],
) -> dict:
    """The pre-flight floor: a row written before takeoff, never scored.

    The runner lands it as the attempt's ``episode.json`` under ``status:
    flying`` (``episode_runner.run_episode``), so an attempt killed
    mid-flight (a Slurm cgroup SIGKILL) leaves its pre-flight plan on disk
    instead of nothing; the landed row overwrites it, and no reader scores a
    ``flying`` row. ``pred_xy`` is the tour's first stop, else the start
    pose. The row carries ``provisional: true``.
    """
    binding_xy: tuple[float, float] = (float(start_xy[0]), float(start_xy[1]))
    if feature_tour.viewpoints:
        vp0 = feature_tour.viewpoints[0]
        binding_xy = (float(vp0.xy[0]), float(vp0.xy[1]))

    scores = score_goal_prediction_citynav_native(
        final_pos_xy=binding_xy,
        pred_xy=binding_xy,
        target_xy=episode.target_xy,
        pos_trajectory=[(float(start_xy[0]), float(start_xy[1])), binding_xy],
        pred_trajectory=[binding_xy],
        success_dist_m=cfg.success_radius_m,
    )
    scores["referent_bucket"] = classify_referent(episode.description)
    scores["steps_taken"] = 0
    scores["compile_s"] = 0.0
    scores["phase_s"] = dict.fromkeys(STOP_PHASES, 0.0)
    scores["detected_nodes"] = 0
    scores["commit_step"] = None
    scores["commit_fired"] = False
    return {
        "episode_id": episode.episode_id,
        "map_name": episode.map_name,
        "description": episode.description,
        "start_xy": list(episode.start_xy),
        "target_xy": list(episode.target_xy),
        "pred_xy": list(binding_xy),
        "final_pos_xy": list(binding_xy),
        "visited_xy": [],
        "provisional": True,
        "metrics": scores,
        "llm_usage": _episode_usage(),
    }


def stamp_engine_costs(
    rec: dict, *, late_stop_results: int, perception, search_loop,
    reasoners_lost_to_transport: int = 0,
) -> dict:
    """The engine's own costs on its row, beside the shared scores.

    ``late_stop_results``: stop results the round deadline discarded, the
    evidence the Judge never read, counted so a deadline-bound run is
    visible on its rows. What the transport cost without failing the
    episode: Reasoners the compile lost to it (the episode flew on fewer),
    SAHI tiles the segmenter could not answer (their objects are missing
    from the frame) and Reasoner rounds the serve's weather ended without a
    ranking.
    """
    rec["metrics"]["late_stop_results"] = late_stop_results
    rec["metrics"]["reasoners_lost_to_transport"] = int(reasoners_lost_to_transport)
    rec["metrics"]["sam_tiles_failed"] = int(getattr(perception, "sahi_tiles_failed", 0))
    rec["metrics"]["stop_rounds_lost_to_transport"] = int(
        search_loop.state.stop_rounds_lost_to_transport
    )
    return rec
