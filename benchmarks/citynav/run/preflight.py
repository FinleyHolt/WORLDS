"""Pre-flight: the compile that grounds the instruction before takeoff.

Algorithm 1, lines 1-5: L Reasoners, in parallel, *Interpret* q, *Ground*
it with Find and Inspect, and *Ask* (attach predicate questions to graph
objects); the concept union is frozen and the first M valid plans retained;
the tour T is the shared geometric coverage of their observations, ordered.
Paper §III-C, "Agentic Workflow": if no plan is valid, the episode aborts
before flight.

The compile itself is the method's (``SearchLoop.update_compile`` →
``WorldsCompiler.compile``; ``worlds/README.md`` §4). This is the harness's
side of it (:func:`preflight_compile`): run it blocking, so the drone never
takes off into an uncompiled state; freeze the segmenter's concept union to
what it produced; read back the tour the synthesizer wrote
(``compile/turn_NNNN/tour.json``); and gate on that tour having a stop. A
compile the infrastructure failed re-queues the episode; one that leaves no
stop is the abort, scored as a failure
(:func:`benchmarks.citynav.run.finish.preflight_abort_rec`). Either way the
attempt's ``pre_flight_health.json`` says which. A compile that kept a
Reasoner names how many the transport lost, and the row counts them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from worlds.search.feature_tour import FeatureTour
from worlds.search.reasoning.errors import CompileInfraError

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.episode_setup import EpisodeState

log = logging.getLogger(__name__)


class Preflight(NamedTuple):
    """What the pre-flight hands the episode: the tour, why it has no stop
    (``None`` when it has one), and how many Reasoners the transport lost
    in the compile (``ensemble.lost_to_transport_rids``)."""

    tour: FeatureTour
    no_tour_reason: str | None
    reasoners_lost_to_transport: int


def preflight_compile(
    *,
    search_loop,
    state: EpisodeState,
    episode: CityNavEpisode,
    freeze_concepts: Callable[[], None],
) -> Preflight:
    """Algorithm 1, lines 1-5, from the start pose: the blocking compile,
    the concept freeze, and the tour it wrote.

    Returns the tour and, when it has no stop, why (``no_plans``,
    ``no_pose_resolvable_observations`` or ``all_reasoners_broken``); the
    caller then aborts before takeoff. A ``CompileInfraError`` propagates:
    the episode never got a fair run, ``is_infra_fault`` reads it as
    infrastructure, and the attempt is re-queued, never scored.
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
        _write_pre_flight_health(
            {
                "kind": "preflight_compile",
                "status": "infra_error",
                "cause": exc.cause_tag,
                "message": str(exc),
            },
        )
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
            _summarize_turn(step=0, result=result.raw, state=state, target_xy=episode.target_xy),
        )
    log.info(
        "Pre-flight: initial compile done in %.1fs",
        time.perf_counter() - t0,
    )
    # Lock the segmenter's concept catalogue to whatever the pre-flight
    # compile produced. The SearchLoop has already pushed the turn-0 union
    # into the provider via ``sam_concept_setter`` inside
    # ``update_compile``; freezing here makes any later in-flight compile
    # turn (new operator intel) a no-op for it. Frozen even when the
    # compile returned nothing, so a crashed pre-flight cannot be patched
    # later by a stray turn.
    freeze_concepts()

    # The tour-has-a-stop gate. The synthesizer wrote tour.json under
    # ``compile/turn_NNNN/``, and the sweep flies the same file. No stop
    # survives when every alive Reasoner produced no pose-resolvable
    # observation, or every Reasoner was broken.
    raw = result.raw if result is not None else {}
    lost = len((raw.get("ensemble") or {}).get("lost_to_transport_rids") or [])
    feature_tour = FeatureTour.from_tour_json(os.environ.get("SEARCH_COMPILE_WORKDIR"))
    if feature_tour.viewpoints:
        return Preflight(feature_tour, None, lost)
    return Preflight(feature_tour, _no_tour(raw, episode), lost)


def _no_tour(raw: dict, episode: CityNavEpisode) -> str:
    """Why the compile left no stop, recorded on ``pre_flight_health.json``
    and in the log."""
    ensemble = raw.get("ensemble") or {}
    n_valid = int(ensemble.get("n_valid") or 0)
    alive = list(ensemble.get("alive_rids") or [])
    broken = list(ensemble.get("broken_rids") or [])
    if not alive and not broken:
        reason = "no_plans"
    elif alive:
        # Reasoners survived the broken filter but the
        # synthesizer produced zero stops -- every observation
        # failed pose resolution or had no grounded leaf.
        reason = "no_pose_resolvable_observations"
    else:
        reason = "all_reasoners_broken"
    _write_pre_flight_health(
        {
            "kind": "preflight_compile",
            "status": "no_tour",
            "cause": reason,
            "n_valid": n_valid,
            "alive_rids": alive,
            "broken_rids": broken,
        },
    )
    log.error(
        "pre-flight compile produced no tour stops "
        "(reason=%s, n_valid=%d, alive_rids=%s, broken_rids=%s); "
        "aborting before takeoff (instruction=%r)",
        reason,
        n_valid,
        alive,
        broken,
        episode.description,
    )
    return reason


def _write_pre_flight_health(payload: dict) -> None:
    """Write ``pre_flight_health.json`` into the attempt's directory
    (``SEARCH_COMPILE_WORKDIR``), atomically; nothing without one."""
    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    workdir = Path(workdir_env) if workdir_env else None
    if workdir is None:
        return
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        target = workdir / "pre_flight_health.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, target)
    except OSError as exc:
        log.warning("pre_flight_health.json write failed: %s", exc)


_STATUS_KEYS_FOR_SUMMARY = (
    "resolved",
    "substituted",
    "no_search",
    "no_match",
    "off_tile",
    "failed",
)


def _summarize_turn(
    *,
    step: int,
    result: dict,
    state: EpisodeState,
    target_xy: tuple[float, float],
) -> str:
    """One-line per-turn summary for ``flight/turns.log``."""
    receipt = result.get("receipt") or {}
    clauses = receipt.get("clauses") or []
    by_status: dict[str, int] = {}
    for c in clauses:
        s = str((c or {}).get("status") or "unknown")
        by_status[s] = by_status.get(s, 0) + 1
    status_field = "/".join(
        f"{k}={by_status.get(k, 0)}" for k in _STATUS_KEYS_FOR_SUMMARY
    )

    dist_to_target = math.hypot(
        float(state.pose_xy[0]) - float(target_xy[0]),
        float(state.pose_xy[1]) - float(target_xy[1]),
    )

    ensemble = result.get("ensemble") or {}
    alive_rids = list(ensemble.get("alive_rids") or [])
    broken_rids = list(ensemble.get("broken_rids") or [])
    launch_l = int(ensemble.get("launch_l") or 0)
    target_noun = receipt.get("target_noun") or "?"
    llm_summary = (
        f"target={target_noun!r} reasoners={len(alive_rids)}/{launch_l} "
        f"alive={alive_rids} broken={broken_rids}"
    )
    return (
        f"turn={step} dist_target={dist_to_target:.0f}m "
        f"{status_field} llm_decision={llm_summary}"
    )
