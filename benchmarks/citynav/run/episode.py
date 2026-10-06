"""One CityNav episode: the engine behind ``worlds-bench``.

This is NOT the CLI: :mod:`benchmarks.citynav.run.cli` is the split loop and
calls into here once per episode (through ``episode_runner``). Everything
below is the single-episode pipeline.

Per episode:
  1. Load the block (:func:`load_block_assets`, the graph, its mask cache)
     and sample the start altitude. A baseline policy takes the loaded
     episode from here (:data:`benchmarks.citynav.run.config.POLICIES`).
  2. Pre-flight compile: the reasoner ensemble grounds the instruction
     against the prebaked world-state graph and synthesizes one sensing
     tour (``tour.json``).
  3. Compliant-parallel sweep: Phase A renders each stop's ortho nadir
     crop, segments it and folds the masks into the graph; Phases B and C
     run each stop's Examiner and every Reasoner's round at it; Phase D
     calls the Judge to commit a target.
  4. :func:`benchmarks.citynav.run.replay.synthesize_compliant_trajectory`
     replays the immutable tour + committed transit as a discrete 6-action
     flight under the action budget (``max_steps``), yielding the
     submittable trajectory (the drone's stop pose ``final_pos_xy``, scored
     as the ``pos_to_goal`` family) and the committed predicted goal
     ``pred_xy`` (``snap.confirmed_target_xy``, scored as the
     ``pred_to_goal`` family) that :mod:`benchmarks.citynav.scoring` scores.

The public names are the seam the other harnesses build on: a baseline
(``baselines/seam.py``) flies its episode through :class:`EpisodeState`,
:func:`make_perception` and :func:`finish_episode`; a flight
(``benchmarks/flight/harness.py``) loads its block and builds its compiler
and segmenter through :func:`load_block_assets`, :func:`build_compiler` and
:func:`make_perception`.

Prereqs: CityNav data fetched + baked (scripts/fetch_upstream.sh +
scripts/bake_data.sh), an OpenAI-compatible vision LLM endpoint, and a
SAM 3.1 segmentation server at ``SAM_SERVER_URL``.
"""

from __future__ import annotations

import importlib
import logging
import math
import time
import traceback
from collections.abc import Callable
from typing import Any


from benchmarks.citynav.dataset import CityNavEpisode, parse_episode
from benchmarks.citynav.run.block import (
    BlockAssets,
    WorldBounds,
    block_asset_problems,
    load_block_assets,
)
from benchmarks.citynav.run.config import POLICIES, RunConfig
from benchmarks.citynav.run.episode_setup import (
    EpisodeState,
    build_compiler,
    load_block_graph,
    make_perception,
    sample_start_altitude,
    start_engine,
)
from benchmarks.citynav.run.adjudicate import judge_after_replay
from benchmarks.citynav.run.pass_sweep import STOP_PHASES, run_pass_sweep
from benchmarks.citynav.run.preflight import preflight_compile
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from benchmarks.citynav.scoring import classify_referent, score_goal_prediction_citynav_native
from worlds.llm.http import episode_usage as _episode_usage
from worlds.search import (
    WorldsCompiler,
)
from worlds.search.feature_tour import FeatureTour
from worlds.search.reasoning.errors import (
    is_cuda_oom,
    is_infra_fault,
    is_transient_infra,
)

log = logging.getLogger(__name__)

#: The seam the other harnesses build on (module docstring): a baseline
#: (``baselines/seam.py``), a flight (``benchmarks/flight/harness.py``) and
#: the CLI import these names from here.
__all__ = [
    "BlockAssets",
    "EpisodeState",
    "WorldBounds",
    "block_asset_problems",
    "build_compiler",
    "dispatch_one",
    "finish_episode",
    "load_block_assets",
    "make_perception",
    "policy_entry",
]


def _build_provisional_rec(
    *,
    episode: CityNavEpisode,
    cfg: RunConfig,
    feature_tour: "FeatureTour",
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


def _run_episode(
    row: dict,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    row_index: int | None = None,
    provisional_sink: Callable[[dict], None] | None = None,
) -> dict | None:
    """Fly one episode and return its row; ``None`` when it never got a fair run.

    An infrastructure failure (``is_infra_fault``) propagates, and so does a
    row that does not parse: neither is the method's doing, and the caller
    re-queues the episode. Any other exception is the method failing on this
    episode, and it lands as a scored failure (``_crashed_rec``) rather than
    leaving the denominator.
    """
    episode = parse_episode(row, row_index=row_index)
    flown: list[tuple[float, float]] = []
    t0 = time.monotonic()
    try:
        return _fly_episode(
            episode, compiler, objects_by_map, cfg,
            provisional_sink=provisional_sink, flown=flown,
        )
    except Exception as exc:  # classified, never swallowed
        if is_infra_fault(exc):
            raise
        log.exception(
            "episode %s raised %s; it lands as a scored failure",
            episode.episode_id, type(exc).__name__,
        )
        return _crashed_rec(
            cfg=cfg, episode=episode, exc=exc, flown=flown, wall_s=time.monotonic() - t0,
        )


def _crashed_rec(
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


def _fly_episode(
    episode: CityNavEpisode,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    *,
    provisional_sink: Callable[[dict], None] | None,
    flown: list[tuple[float, float]],
) -> dict | None:
    """The episode's flight and its row. ``flown`` takes the replay's track
    as soon as the replay has flown it."""
    objs_for_map = objects_by_map.get(episode.map_name, [])
    if not objs_for_map:
        log.warning("  skip %s: no CityRefer objects", episode.episode_id)
        return None

    assets, graph = load_block_graph(episode.map_name, cfg)
    start_alt_m, ortho_ground_z_m = sample_start_altitude(cfg, episode)
    if cfg.policy != "worlds":
        # The seam: a baseline takes the loaded episode from here and hands
        # back the same row the scoring epilogue below would. Its entry is
        # resolved by name (``POLICIES``): the baselines build on this
        # module, so it never imports them.
        return policy_entry(cfg.policy)(
            cfg=cfg,
            episode=episode,
            assets=assets,
            graph=graph,
            start_alt_m=start_alt_m,
            ground_z_m=ortho_ground_z_m,
        )
    engine = start_engine(
        cfg=cfg,
        episode=episode,
        assets=assets,
        graph=graph,
        compiler=compiler,
        start_alt_m=start_alt_m,
        ground_z_m=ortho_ground_z_m,
    )
    state, search_loop = engine.state, engine.search_loop
    perception, tile_frame = engine.perception, engine.tile_frame
    sam_concept_freezer = perception.concept_provider.freeze
    t_start = time.monotonic()

    steps_taken = 0

    # The replay starts from the spawn pose: CityNav's six-action contract
    # (Lee et al. 2406.14240v3) is flown after the sweep, by
    # ``synthesize_compliant_trajectory``.
    _synth_start_pose_xyh = (
        float(state.pose_xy[0]),
        float(state.pose_xy[1]),
        float(state.heading_deg),
    )
    _synth_start_alt = float(state.altitude_m)

    feature_tour, reason = preflight_compile(
        search_loop=search_loop,
        state=state,
        episode=episode,
        freeze_concepts=sam_concept_freezer,
    )
    if reason is not None:
        # No committed target (all reasoners broken / no resolvable
        # tour) means the drone never takes off. Record a scored
        # FAILURE (SR_pred=SR_pos=0, NE=start->target) instead of
        # returning None, so every completed episode carries metrics
        # and downstream scoring never has to treat a legitimate
        # no-commit failure as missing/None.
        _pred_xy = (float(episode.start_xy[0]), float(episode.start_xy[1]))
        _pos_traj = [_pred_xy]
        _scores = score_goal_prediction_citynav_native(
            final_pos_xy=_pred_xy,
            pred_xy=_pred_xy,
            target_xy=episode.target_xy,
            pos_trajectory=_pos_traj,
            pred_trajectory=[_pred_xy],
            success_dist_m=cfg.success_radius_m,
        )
        # No target was committed and the drone never flew: the episode
        # fails on every success key, headline and family alike
        # (start-near-target would otherwise score a spurious hit), while
        # NE stays the honest start->target distance.
        for _key in (
            "SR", "OSR", "sr_pos_to_goal", "sr_pred_to_goal",
            "osr_pos_to_goal", "osr_pred_to_goal",
        ):
            _scores[_key] = 0
        _scores["spl_pos"] = 0.0
        _scores["referent_bucket"] = classify_referent(episode.description)
        _scores["steps_taken"] = 0
        _scores["compile_s"] = round(time.monotonic() - t_start, 2)
        _scores["phase_s"] = dict.fromkeys(STOP_PHASES, 0.0)
        _scores["detected_nodes"] = 0
        _scores["commit_step"] = None
        _scores["commit_fired"] = False
        _scores["min_dist_to_target_m"] = round(
            _scores.get("ne_pos_to_goal", 0.0), 1
        )
        _scores["frames_within_R20"] = 0
        _scores["frames_within_R200"] = 0
        _scores["no_tour_reason"] = reason
        return {
            "episode_id": episode.episode_id,
            "map_name": episode.map_name,
            "description": episode.description,
            "start_xy": list(episode.start_xy),
            "target_xy": list(episode.target_xy),
            "pred_xy": list(_pred_xy),
            "final_pos_xy": list(_pred_xy),
            "visited_xy": [list(p) for p in _pos_traj],
            "metrics": _scores,
            "llm_usage": _episode_usage(clear=True),
        }

    # Never-None floor: stream a scored provisional prediction (the
    # compiler's best pre-flight binding) before takeoff. If the runner is
    # SIGKILLed mid-flight (Slurm cgroup OOM), this row is what
    # the row carries instead of nothing; the real commit
    # appends a superseding row at episode end. Best-effort; a failure
    # here must never abort the flight.
    if provisional_sink is not None:
        try:
            provisional_sink(
                _build_provisional_rec(
                    episode=episode,
                    cfg=cfg,
                    feature_tour=feature_tour,
                    start_xy=state.pose_xy,
                )
            )
        except OSError as exc:
            log.warning("provisional prediction write failed (non-fatal): %s", exc)

    # Compliant-parallel sweep: Phase A batched render+SAM, Phases B and C
    # each stop's Examiner and Reasoner rounds, Phase D the Judge producing
    # the commit. The sweep is COMPUTE only;
    # ``synthesize_compliant_trajectory`` then rebuilds
    # ``visited_xy``/``pred_xy`` from a deterministic discrete-action
    # replay of the tour + the commit leg (no perception, no LLM) so
    # benchmarks.citynav.scoring derives fully CityNav-compliant OSR/SPL/NE.
    phase_s, late_stop_results = run_pass_sweep(
        cfg=cfg,
        state=state,
        assets=assets,
        episode=episode,
        tile_frame=tile_frame,
        perception=perception,
        search_loop=search_loop,
        feature_tour=feature_tour,
    )
    steps_taken = synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=episode,
        feature_tour=feature_tour,
        start_pose_xyh=_synth_start_pose_xyh,
        start_alt=_synth_start_alt,
    )
    flown.extend(state.visited_xy)

    # When the sweep ended without a committed target (nothing the ladder
    # could ground), the Judge is asked once more with its extensions
    # spent, after the replay, so that commit leaves the scored pose
    # unchanged.
    judge_after_replay(search_loop=search_loop, state=state)

    compile_s = time.monotonic() - t_start

    rec = finish_episode(
        cfg=cfg,
        episode=episode,
        state=state,
        steps_taken=steps_taken,
        phase_s=phase_s,
        compile_s=compile_s,
    )
    # Stop results the round deadline discarded: the evidence the Judge
    # never read, counted so a deadline-bound run is visible on its rows.
    rec["metrics"]["late_stop_results"] = late_stop_results
    # What the transport cost without failing the episode: SAHI tiles the
    # segmenter could not answer (their objects are missing from the frame)
    # and Reasoner rounds the serve's weather ended without a ranking.
    rec["metrics"]["sam_tiles_failed"] = int(getattr(perception, "sahi_tiles_failed", 0))
    rec["metrics"]["stop_rounds_lost_to_transport"] = int(
        search_loop.state.stop_rounds_lost_to_transport
    )
    return rec






# ---------------------------------------------------------------------------
# The compiler, the policy, and one episode's dispatch
# ---------------------------------------------------------------------------


def policy_entry(policy: str) -> Callable[..., dict]:
    """The callable that flies an episode under ``policy`` (a baseline), as
    :data:`benchmarks.citynav.run.config.POLICIES` names it: called with the
    loaded episode (``cfg``, ``episode``, ``assets``, ``graph``,
    ``start_alt_m``, ``ground_z_m``), it returns the episode's row."""
    entry = POLICIES[policy]
    if entry is None:
        raise ValueError(f"policy {policy!r} is this runner's own; it has no entry to resolve")
    module, _, name = entry.partition(":")
    return getattr(importlib.import_module(module), name)

def dispatch_one(
    *,
    row: dict,
    orig_idx: int,
    idx: int,
    total: int,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    provisional_sink: Callable[[dict], None],
) -> tuple[dict | None, str | None]:
    """Run one episode and return its row.

    ``_run_episode`` lands the method's own failures as scored rows, so an
    exception reaching here never got a fair run: an infrastructure fault
    or a row that does not parse. It is logged with its traceback, the
    CUDA/CuPy-OOM or infra token is emitted when it applies, and no row is
    returned. Returns ``(rec, None)``, or ``(None, infra)`` naming why the
    attempt never got a fair run: ``cuda_oom``, the exception's class, or
    ``no_record`` when the episode returned none (a block with no answer
    key). The runner records it as ``infra`` and re-queues the episode.
    ``provisional_sink`` takes the pre-flight floor row
    (:func:`_build_provisional_rec`) before takeoff.
    """
    try:
        rec = _run_episode(
            row,
            compiler,
            objects_by_map,
            cfg,
            row_index=orig_idx,
            provisional_sink=provisional_sink,
        )
    except Exception as e:
        log.error("  fail row %d: %s", idx, e)
        traceback.print_exc(limit=30)
        try:
            _eid = parse_episode(row, row_index=orig_idx).episode_id
        except Exception:
            _eid = f"row{orig_idx}"
        if is_cuda_oom(e):
            # Deterministic, greppable token for the bench accounting
            # layer: this episode died on a CUDA/CuPy contention OOM before
            # committing a prediction, so it is an infra abort to re-queue
            # and exclude from SR, not a genuine zero.
            log.error("CITYNAV_EPISODE_OOM_ABORT episode_id=%s", _eid)
            return None, "cuda_oom"
        if is_transient_infra(e):
            # Transient shared-server / network fault: the reasoner or the
            # segmenter unreachable, a 5xx, a reset, a timeout under
            # contention. The algorithm never got a fair run.
            log.error(
                "CITYNAV_EPISODE_INFRA_ABORT episode_id=%s type=%s",
                _eid,
                type(e).__qualname__,
            )
        return None, type(e).__qualname__
    if rec is None:
        return None, "no_record"
    m = rec["metrics"]
    log.info(
        "[%d/%d] %s NE=%.1f SR=%d steps=%d det=%d (%.1fs)",
        idx + 1,
        total,
        rec["episode_id"],
        m["NE"],
        m["SR"],
        m["steps_taken"],
        m["detected_nodes"],
        m["compile_s"],
    )
    return rec, None
