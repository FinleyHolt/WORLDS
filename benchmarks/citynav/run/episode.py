"""One CityNav episode, in the order of the paper's Algorithm 1.

:mod:`benchmarks.citynav.run.cli` is the split loop; it flies each episode
through :func:`run_episode` here, which lands its row. ``_fly_episode``
reads as Algorithm 1 does, each phase a named function in a module named
for it:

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
its episode through :class:`EpisodeState`, :func:`make_perception`,
:func:`tile_frame` and :func:`finish_episode`; a flight
(``benchmarks/flight/harness.py``) loads its block and builds its compiler
and segmenter through :func:`load_block_assets`, :func:`build_compiler` and
:func:`make_perception`; the CLI checks every block before a run through
:func:`block_asset_problems` and flies each episode through
:func:`run_episode`.

Prereqs: CityNav data fetched + baked (scripts/fetch_upstream.sh +
scripts/bake_data.sh), an OpenAI-compatible vision LLM endpoint, and a
SAM 3.1 segmentation server at ``SAM_SERVER_URL``.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.dataset import CityNavEpisode, parse_episode
from benchmarks.citynav.run.adjudicate import judge_after_replay
from benchmarks.citynav.run.block import block_asset_problems, load_block_assets
from benchmarks.citynav.run.config import POLICIES, RunConfig
from benchmarks.citynav.run.episode_setup import (
    EpisodeState,
    build_compiler,
    load_block_graph,
    make_perception,
    start_altitude,
    start_engine,
    tile_frame,
)
from benchmarks.citynav.run.finish import (
    crashed_rec,
    finish_episode,
    preflight_abort_rec,
    stamp_engine_costs,
)
from benchmarks.citynav.run.pass_sweep import run_pass_sweep
from benchmarks.citynav.run import record
from benchmarks.citynav.run.preflight import preflight_compile
from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from worlds.search import WorldsCompiler
from worlds.search.reasoning.errors import is_cuda_oom, is_infra_fault, is_transient_infra

log = logging.getLogger(__name__)

#: The seam the other harnesses build on (module docstring): a baseline
#: (``baselines/seam.py``), a flight (``benchmarks/flight/harness.py``) and
#: the CLI import these names from here.
__all__ = [
    "EpisodeState",
    "block_asset_problems",
    "build_compiler",
    "finish_episode",
    "load_block_assets",
    "make_perception",
    "run_episode",
    "tile_frame",
]


def run_episode(
    row: dict,
    cfg: RunConfig,
    compiler: WorldsCompiler | None,
    out_root: Path,
    *,
    workdir: Path,
    orig_idx: int = 0,
    idx: int = 0,
    total: int = 1,
) -> tuple[dict | None, str | None]:
    """Fly one episode into its attempt directory ``workdir`` and land its
    row; return ``(landed row, None)`` or ``(None, infra)``.

    Both workdir handles are set: the process-global ``SEARCH_COMPILE_WORKDIR``
    that the wire log and the search loop resolve their artifacts from, and the
    compiler's own sink, which captured a directory when it was built. Setting
    one and not the other writes this episode's artifacts into the previous
    episode's directory.

    ``_run_episode`` lands the method's own failures as scored rows
    (``crashed``, the row carrying its traceback), so an exception reaching
    here never got a fair run: an infrastructure fault (CUDA/CuPy contention,
    a serve that died under the episode). It is logged with its traceback,
    the CUDA/CuPy-OOM or infra token is emitted when it applies, and no row
    is landed; ``infra`` names why: ``cuda_oom``, or the exception's class.
    The runner records it as ``infra`` and re-queues the episode; never a
    scored zero.
    """
    (workdir / "flight").mkdir(parents=True, exist_ok=True)
    os.environ["SEARCH_COMPILE_WORKDIR"] = str(workdir)
    if compiler is not None:
        compiler.workdir = workdir
    try:
        rec = _run_episode(row, compiler, cfg, row_index=orig_idx)
    except Exception as e:
        log.error("  fail row %d: %s", idx, e)
        traceback.print_exc(limit=30)
        _eid = parse_episode(row, row_index=orig_idx).episode_id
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
        m["wall_s"],
    )
    status = _episodes.STATUS_CRASHED if "traceback" in rec else _episodes.STATUS_OK
    return record.write_attempt(rec, workdir=workdir, out_root=out_root, status=status), None


def _run_episode(
    row: dict,
    compiler: WorldsCompiler | None,
    cfg: RunConfig,
    row_index: int,
) -> dict:
    """Fly one episode and return its row.

    An infrastructure failure (``is_infra_fault``) propagates: it is not the
    method's doing, and the caller re-queues the episode. The CLI parses
    every selected row, and refuses one whose start pose carries no heading,
    before any episode flies. Any other exception is the method failing on
    this episode, and it lands as a scored failure (:func:`crashed_rec`)
    rather than leaving the denominator.
    """
    episode = parse_episode(row, row_index=row_index)
    flown: list[tuple[float, float]] = []
    t0 = time.monotonic()
    try:
        rec = _fly_episode(episode, compiler, cfg, flown=flown)
    except Exception as exc:  # classified, never swallowed
        if is_infra_fault(exc):
            raise
        log.exception(
            "episode %s raised %s; it lands as a scored failure",
            episode.episode_id, type(exc).__name__,
        )
        rec = crashed_rec(cfg=cfg, episode=episode, exc=exc, flown=flown)
    # The episode's worker seconds, setup to row, whatever the arm or the
    # ending: Table III's worker hours sum them.
    rec["metrics"]["wall_s"] = round(time.monotonic() - t0, 2)
    return rec


def _fly_episode(
    episode: CityNavEpisode,
    compiler: WorldsCompiler | None,
    cfg: RunConfig,
    *,
    flown: list[tuple[float, float]],
) -> dict:
    """Algorithm 1 for one episode, and its row (module docstring).
    ``flown`` takes the replay's track as soon as the replay has flown it."""
    # Setup: Algorithm 1's inputs.
    assets, graph = load_block_graph(episode.map_name)
    start_alt_m, ground_z_m = start_altitude(cfg, episode)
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
        start_xy=episode.start_xy,
        assets=assets,
        graph=graph,
        compiler=compiler,
        start_alt_m=start_alt_m,
        ground_z_m=ground_z_m,
    )
    state, search_loop = engine.state, engine.search_loop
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
    feature_tour, reasoners_lost = preflight_compile(
        search_loop=search_loop,
        state=state,
        episode=episode,
        freeze_concepts=engine.perception.concept_provider.freeze,
    )
    if not feature_tour.viewpoints:
        return preflight_abort_rec(
            cfg=cfg,
            episode=episode,
            reasoners_lost_to_transport=reasoners_lost,
        )

    # The pass sweep, lines 6-14: compute only, over teleported stops; the
    # commit lands on ``state.belief_snapshot``.
    late_stop_results = run_pass_sweep(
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
