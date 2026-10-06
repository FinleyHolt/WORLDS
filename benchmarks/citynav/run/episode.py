"""One CityNav episode, in the order of the paper's Algorithm 1.

:mod:`benchmarks.citynav.run.cli` is the split loop; it flies each episode
through :mod:`~benchmarks.citynav.run.episode_runner`, which calls
:func:`dispatch_one` here. ``_fly_episode`` reads as Algorithm 1 does, each
phase a named function in a module named for it:

  setup       Algorithm 1's inputs: the block's prior graph G (§III-B),
              the start pose ξ, the perception client and the search loop
              (:mod:`~benchmarks.citynav.run.block`,
              :mod:`~benchmarks.citynav.run.episode_setup`). A baseline
              policy takes the loaded episode from here
              (:data:`benchmarks.citynav.run.config.POLICIES`).
  pre-flight  lines 1-5: L Reasoners Interpret, Ground and Ask; the
              concept union frozen; the first M valid plans kept; the tour
              T. With no valid plan the episode aborts before flight
              (:mod:`~benchmarks.citynav.run.preflight`).
  pass sweep  lines 6-14, pass by pass: every stop perceived (line 8,
              :mod:`~benchmarks.citynav.run.perceive`), graded by the
              Examiner and taken in by every Reasoner (lines 9-10,
              :mod:`~benchmarks.citynav.run.stop_round`), then the Judge,
              who commits or appends stops for another pass (lines 11-14,
              :mod:`~benchmarks.citynav.run.adjudicate`); the loop is
              :mod:`~benchmarks.citynav.run.pass_sweep`.
  replay      lines 16-18: every recorded stop in tour order, then the
              commit leg, as a discrete six-action flight cut at the budget
              B (§IV-A, "Trajectory scoring";
              :mod:`~benchmarks.citynav.run.replay`).
  fallback    line 15, when the sweep committed nothing: the Judge once
              more, after the replay, so the scored pose is unchanged
              (:func:`~benchmarks.citynav.run.adjudicate.judge_after_replay`).
  finish      line 18: the reached pose scored and the row built
              (:mod:`~benchmarks.citynav.run.finish`).

The public names are the seam the other harnesses build on, and they stay
importable from here (``__all__``): a baseline (``baselines/seam.py``) flies
its episode through :class:`EpisodeState`, :func:`make_perception` and
:func:`finish_episode`; a flight (``benchmarks/flight/harness.py``) loads its
block and builds its compiler and segmenter through
:func:`load_block_assets`, :func:`build_compiler` and
:func:`make_perception`; the CLI checks every block before a run through
:func:`block_asset_problems`.

Prereqs: CityNav data fetched + baked (scripts/fetch_upstream.sh +
scripts/bake_data.sh), an OpenAI-compatible vision LLM endpoint, and a
SAM 3.1 segmentation server at ``SAM_SERVER_URL``.
"""

from __future__ import annotations

import importlib
import logging
import time
import traceback
from collections.abc import Callable

from benchmarks.citynav.dataset import CityNavEpisode, parse_episode
from benchmarks.citynav.run.adjudicate import judge_after_replay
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
from benchmarks.citynav.run.finish import (
    crashed_rec,
    finish_episode,
    preflight_abort_rec,
    provisional_rec,
    stamp_engine_costs,
)
from benchmarks.citynav.run.pass_sweep import run_pass_sweep
from benchmarks.citynav.run.preflight import preflight_compile
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from worlds.search import WorldsCompiler
from worlds.search.reasoning.errors import is_cuda_oom, is_infra_fault, is_transient_infra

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
    ``provisional_sink`` takes the provisional row written before takeoff
    (:func:`~benchmarks.citynav.run.finish.provisional_rec`).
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
    row that does not parse, or whose start pose carries no heading (every
    CityNav row does; the drone starts facing it): neither is the method's
    doing, and the caller re-queues the episode. Any other exception is the
    method failing on this episode, and it lands as a scored failure
    (:func:`crashed_rec`) rather than leaving the denominator.
    """
    episode = parse_episode(row, row_index=row_index)
    if episode.start_heading_deg is None:
        raise ValueError(
            f"{episode.episode_id}: trajectory[0] carries no start heading "
            "([x, y, z, yaw, pitch] or [x, y, z, dx, dy, dz], as upstream CityNav's rows do)"
        )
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
        return crashed_rec(
            cfg=cfg, episode=episode, exc=exc, flown=flown, wall_s=time.monotonic() - t0,
        )


def _fly_episode(
    episode: CityNavEpisode,
    compiler: WorldsCompiler | None,
    objects_by_map: dict,
    cfg: RunConfig,
    *,
    provisional_sink: Callable[[dict], None] | None,
    flown: list[tuple[float, float]],
) -> dict | None:
    """Algorithm 1 for one episode, and its row (module docstring).
    ``flown`` takes the replay's track as soon as the replay has flown it."""
    objs_for_map = objects_by_map.get(episode.map_name, [])
    if not objs_for_map:
        log.warning("  skip %s: no CityRefer objects", episode.episode_id)
        return None

    # Setup: Algorithm 1's inputs.
    assets, graph = load_block_graph(episode.map_name, cfg)
    start_alt_m, ground_z_m = sample_start_altitude(cfg, episode)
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
            ground_z_m=ground_z_m,
        )
    engine = start_engine(
        cfg=cfg,
        episode=episode,
        assets=assets,
        graph=graph,
        compiler=compiler,
        start_alt_m=start_alt_m,
        ground_z_m=ground_z_m,
    )
    state, search_loop = engine.state, engine.search_loop
    t_start = time.monotonic()
    # The replay starts from the spawn pose, facing upstream's start heading:
    # CityNav's six-action contract (Lee et al. 2406.14240v3) is flown after
    # the sweep, and the turn to the first stop costs actions as the
    # benchmark charges them. The compile and the sweep before it work
    # north-up, as every frame a model reads is.
    start_pose_xyh = (
        float(state.pose_xy[0]),
        float(state.pose_xy[1]),
        float(episode.start_heading_deg),
    )
    start_alt = float(state.altitude_m)

    # Pre-flight, lines 1-5: no tour with a stop means no takeoff, a scored
    # failure rather than a missing row.
    feature_tour, no_tour_reason, reasoners_lost = preflight_compile(
        search_loop=search_loop,
        state=state,
        episode=episode,
        freeze_concepts=engine.perception.concept_provider.freeze,
    )
    if no_tour_reason is not None:
        return preflight_abort_rec(
            cfg=cfg,
            episode=episode,
            reason=no_tour_reason,
            compile_s=time.monotonic() - t_start,
            reasoners_lost_to_transport=reasoners_lost,
        )

    # Never-None floor: stream the pre-flight plan as a row before takeoff,
    # so an attempt SIGKILLed mid-flight (a Slurm cgroup OOM) leaves it on
    # disk instead of nothing; the landed row supersedes it. Best-effort: a
    # failure here must never abort the flight.
    if provisional_sink is not None:
        try:
            provisional_sink(
                provisional_rec(
                    episode=episode,
                    cfg=cfg,
                    feature_tour=feature_tour,
                    start_xy=state.pose_xy,
                )
            )
        except OSError as exc:
            log.warning("provisional prediction write failed (non-fatal): %s", exc)

    # The pass sweep, lines 6-14: compute only, over teleported stops; the
    # commit lands on ``state.belief_snapshot``.
    phase_s, late_stop_results = run_pass_sweep(
        cfg=cfg,
        state=state,
        assets=assets,
        episode=episode,
        tile_frame=engine.tile_frame,
        perception=engine.perception,
        search_loop=search_loop,
        feature_tour=feature_tour,
    )
    # The replay, lines 16-18: the recorded stops and the commit leg as a
    # deterministic discrete-action flight (no perception, no model), from
    # which the scorer derives CityNav-compliant NE, SR, OSR and SPL.
    steps_taken = synthesize_compliant_trajectory(
        cfg=cfg,
        state=state,
        episode=episode,
        feature_tour=feature_tour,
        start_pose_xyh=start_pose_xyh,
        start_alt=start_alt,
    )
    flown.extend(state.visited_xy)
    # Line 15 when the sweep committed nothing: after the replay, so that
    # commit leaves the scored pose unchanged (and a transport fault there
    # is recorded, not re-queued).
    lost_judge_path = judge_after_replay(search_loop=search_loop, state=state)

    # Line 18: the reached pose scored.
    rec = finish_episode(
        cfg=cfg,
        episode=episode,
        state=state,
        steps_taken=steps_taken,
        phase_s=phase_s,
        compile_s=time.monotonic() - t_start,
    )
    if lost_judge_path is not None:
        rec["commit_path"] = lost_judge_path
    return stamp_engine_costs(
        rec,
        late_stop_results=late_stop_results,
        perception=engine.perception,
        search_loop=search_loop,
        reasoners_lost_to_transport=reasoners_lost,
    )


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
