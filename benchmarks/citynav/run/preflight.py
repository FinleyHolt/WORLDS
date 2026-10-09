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
import os
import time
from collections.abc import Callable
from pathlib import Path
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
    except CompileInfraError:
        log.error(
            "pre-flight compile FAILED on INFRASTRUCTURE "
            "(serve unreachable); the reasoners were valid -- this is NOT a "
            "model/grounding miss. Aborting before takeoff. "
            "instruction=%r",
            episode.description,
        )
        raise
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
    feature_tour = FeatureTour.from_tour_json(
        Path(os.environ["SEARCH_COMPILE_WORKDIR"]) / "compile" / "turn_0000" / "tour.json")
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
