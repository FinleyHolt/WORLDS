"""The pass sweep: the tour's stops perceived, graded and judged, pass by pass.

Algorithm 1, lines 6-14: loop over passes; in each, for each stop of the
tour T in order, acquire the observation and update G from perception
(line 8), the Examiner grades each observed object (line 9) and the
Reasoners update their evidence and rankings (line 10); then the Judge
selects a target or requests another pass (lines 11-13), whose appended
stops the next pass flies (line 14). Paper §III-C, "Tour synthesis": the
tour is fixed during a pass, one traversal of its stops, and the Judge can
add stops between passes.

Each pass runs in phases, each its own module:

  A    :mod:`~benchmarks.citynav.run.perceive`: every new stop rendered,
       segmented and folded into G, in tour order;
  B+C  :mod:`~benchmarks.citynav.run.stop_round`: Phase B preps each stop
       in tour order (the Examiner on the stop's own marked frame, the
       graph's deterministic checks) and Phase C runs every kept Reasoner's
       round at each stop as its prep lands, all under one deadline, in a
       round of its own; then each landed stop is finalized;
  D    :mod:`~benchmarks.citynav.run.adjudicate`: the Judge, and the stops
       it appends for the next pass.

The sweep is compute only: the stops are teleported to and no trajectory is
recorded. The replay (:mod:`benchmarks.citynav.run.replay`) then flies the
recorded tour and the commit leg as the scored discrete flight.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING

from benchmarks.citynav.run.adjudicate import extend_tour, judge_pass
from benchmarks.citynav.run.perceive import perceive_stops
from benchmarks.citynav.run.stop_round import finalize_stops, run_stop_round

if TYPE_CHECKING:
    from benchmarks.citynav.dataset import CityNavEpisode
    from benchmarks.citynav.run.block import BlockAssets
    from benchmarks.citynav.run.config import RunConfig
    from benchmarks.citynav.run.episode_setup import EpisodeState
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)


#: Where a stop's wall goes, in the order the sweep spends it. One log line
#: per stop names each, and the episode row carries the sums under
#: ``metrics.phase_s`` so the speed table can say which phase the wall is.
STOP_PHASES: tuple[str, ...] = ("render", "segment", "project", "fold", "examine")


class StopClock:
    """Per-stop phase seconds, keyed by tour cursor. The phases are batched
    across stops (Phase A renders every stop, then segments every stop), so
    each is a named accumulator rather than a mark on one clock."""

    def __init__(self) -> None:
        self._by_stop: dict[int, dict[str, float]] = {}

    def spent(self, cursor: int, phase: str, t0: float) -> None:
        """Charge the wall since ``t0`` to ``phase`` of the stop at ``cursor``."""
        acc = self._by_stop.setdefault(cursor, dict.fromkeys(STOP_PHASES, 0.0))
        acc[phase] += time.perf_counter() - t0

    def line(self, cursor: int) -> str:
        """The stop's phases, as its log line names them."""
        return " ".join(f"{k}={v:.2f}" for k, v in self._by_stop[cursor].items())

    def sums(self) -> dict[str, float]:
        """Each phase summed over every stop, as the row carries them."""
        return {
            k: round(sum(acc[k] for acc in self._by_stop.values()), 3)
            for k in STOP_PHASES
        }


def run_pass_sweep(
    *,
    cfg: RunConfig,
    state: EpisodeState,
    assets: BlockAssets,
    episode: CityNavEpisode,
    tile_frame,
    perception,
    search_loop,
    feature_tour: FeatureTour,
) -> tuple[dict[str, float], int]:
    """Algorithm 1, lines 6-14, over the pre-flight tour: pass after pass
    until the Judge commits or asks for nothing more.

    The first pass flies the whole tour (the pre-flight gate guarantees it
    has a stop); every later pass flies only the stops the Judge appended.
    The Reasoners' transcripts persist on the search loop across passes, so
    their evidence carries forward without re-feeding old stops (the
    per-stop idempotency guard on ``advance_at_stop_reasoner_for_rid``
    makes a re-feed a silent no-op anyway). The Judge's own counter
    (``judge_extension_count``) caps the passes: once it reaches
    ``cfg.judge_max_extensions`` the Judge's schema offers only
    ``submit_final_target``, so the loop ends on a commit.

    Returns the per-episode phase sums (:data:`STOP_PHASES` -> seconds) and
    the count of stop results discarded because they were in flight when a
    stop round's deadline fired. The commit, if any, is on
    ``state.belief_snapshot``.
    """
    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    sweep_t0 = time.perf_counter()
    clock = StopClock()
    first_cursor = 0
    frame_counter = 0
    pass_idx = 0
    late_results = 0
    while True:
        perceived = perceive_stops(
            cfg=cfg,
            state=state,
            assets=assets,
            episode=episode,
            tile_frame=tile_frame,
            perception=perception,
            search_loop=search_loop,
            feature_tour=feature_tour,
            first_cursor=first_cursor,
            first_step=frame_counter,
            clock=clock,
            pass_idx=pass_idx,
        )
        frame_counter += len(perceived.frames)

        landed = run_stop_round(
            search_loop=search_loop,
            feature_tour=feature_tour,
            perceived=perceived,
            operator_intel=episode.description,
            clock=clock,
            deadline_s=float(cfg.stop_round_deadline_s),
            pass_idx=pass_idx,
        )
        late_results += landed.late
        finalize_stops(search_loop=search_loop, landed=landed, workdir=workdir_env)

        decision = judge_pass(
            search_loop=search_loop,
            state=state,
            episode=episode,
            workdir=workdir_env,
            pass_idx=pass_idx,
        )
        if decision is None:
            break
        first_cursor = extend_tour(
            search_loop=search_loop,
            feature_tour=feature_tour,
            assets=assets,
            decision=decision,
            pass_idx=pass_idx,
        )
        pass_idx += 1

    phase_s = clock.sums()
    log.info(
        "quick-parallel: total sweep %.1fs over %d round(s); %d frames; %s",
        time.perf_counter() - sweep_t0,
        pass_idx + 1,
        frame_counter,
        " ".join(f"{k}={v:.2f}" for k, v in phase_s.items()),
    )
    return phase_s, late_results
