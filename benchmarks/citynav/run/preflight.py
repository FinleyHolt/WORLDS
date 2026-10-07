"""Pre-flight: the compile that grounds the instruction before takeoff.

Algorithm 1, lines 1-5 (§III-C, "Agentic Workflow"). The compile itself is
the method's (``SearchLoop.update_compile`` → ``WorldsCompiler.compile``;
``worlds/README.md`` §4). This is the harness's side: run it blocking,
freeze the segmenter's concept union, read back the tour the synthesizer
wrote (``compile/turn_NNNN/tour.json``), and gate on that tour having a
stop; with none the episode aborts before flight
(:func:`benchmarks.citynav.run.finish.preflight_abort_rec`).
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from worlds.search.feature_tour import FeatureTour
from worlds.search.reasoning.errors import CompileInfraError

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.episode_setup import EpisodeState

log = logging.getLogger(__name__)


def preflight_compile(
    *,
    search_loop,
    state: EpisodeState,
    episode: CityNavEpisode,
    freeze_concepts: Callable[[], None],
) -> tuple[FeatureTour, int]:
    """Algorithm 1, lines 1-5, from the start pose. Returns the tour and how
    many Reasoners the transport lost in the compile; a tour with no stop is
    logged with why. A ``CompileInfraError`` propagates (infra).
    """
    log.info("Pre-flight: running blocking initial compile before takeoff")
    t0 = time.perf_counter()
    try:
        result = search_loop.update_compile(
            step_idx=0,
            pose_xy=state.pose_xy,
            altitude_m=state.altitude_m,
            heading_deg=state.heading_deg,
            instruction=episode.description,
        )
    except CompileInfraError as exc:
        log.error(
            "pre-flight compile FAILED on INFRASTRUCTURE "
            "(reason=%s); the reasoners were valid -- this is NOT a "
            "model/grounding miss. Aborting before takeoff. "
            "instruction=%r",
            exc.cause_tag,
            episode.description,
        )
        raise
    if result is not None:
        log.info(
            "%s",
            _summarize_turn(result=result, state=state, target_xy=episode.target_xy),
        )
    log.info(
        "Pre-flight: initial compile done in %.1fs",
        time.perf_counter() - t0,
    )
    # The compile already pushed its union; freezing makes a later compile
    # turn a no-op for the segmenter. Frozen even when the compile returned
    # nothing.
    freeze_concepts()

    raw = result if result is not None else {}
    lost = len((raw.get("ensemble") or {}).get("lost_to_transport_rids") or [])
    feature_tour = FeatureTour.from_tour_json(os.environ["SEARCH_COMPILE_WORKDIR"])
    if not feature_tour.viewpoints:
        _log_no_tour(raw, episode)
    return feature_tour, lost


def _log_no_tour(raw: dict, episode: CityNavEpisode) -> None:
    """Log why the compile left no stop: the compile's ``error_kind``,
    ``no_plans`` when it returned none."""
    ensemble = raw.get("ensemble") or {}
    launched = int(ensemble.get("launch_l") or 0)
    alive = list(ensemble.get("alive_rids") or [])
    broken = list(ensemble.get("broken_rids") or [])
    reason = raw.get("error_kind") or "no_plans"
    log.error(
        "pre-flight compile produced no tour stops "
        "(reason=%s, launch_l=%d, alive_rids=%s, broken_rids=%s); "
        "aborting before takeoff (instruction=%r)",
        reason,
        launched,
        alive,
        broken,
        episode.description,
    )


def _summarize_turn(
    *,
    result: dict,
    state: EpisodeState,
    target_xy: tuple[float, float],
) -> str:
    """The pre-flight compile's one log line: the start's distance to the
    target (the log is no model's input), the target noun, and the
    Reasoners alive and broken."""
    receipt = result.get("receipt") or {}
    ensemble = result.get("ensemble") or {}
    alive_rids = list(ensemble.get("alive_rids") or [])
    broken_rids = list(ensemble.get("broken_rids") or [])
    dist_to_target = math.hypot(
        float(state.pose_xy[0]) - float(target_xy[0]),
        float(state.pose_xy[1]) - float(target_xy[1]),
    )
    return (
        f"dist_target={dist_to_target:.0f}m target={receipt.get('target_noun') or '?'!r} "
        f"reasoners={len(alive_rids)}/{int(ensemble.get('launch_l') or 0)} "
        f"alive={alive_rids} broken={broken_rids}"
    )
