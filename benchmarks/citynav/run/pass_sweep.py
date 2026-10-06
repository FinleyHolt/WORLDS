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
  B+C  the stop round: Phase B preps each stop in tour order (the
       Examiner on the stop's own marked frame, the graph's deterministic
       checks) and Phase C runs every kept Reasoner's round at each stop as
       its prep lands, all under one deadline; then each landed stop is
       finalized;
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
from typing import TYPE_CHECKING, Any

from benchmarks.citynav.run.adjudicate import extend_tour, judge_pass
from benchmarks.citynav.run.perceive import perceive_stops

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
    import concurrent.futures as _cf

    workdir_env = os.environ.get("SEARCH_COMPILE_WORKDIR")
    sweep_t0 = time.perf_counter()
    clock = StopClock()
    viewpoints_consumed = 0
    frame_counter = 0
    round_idx = 0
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
            first_cursor=viewpoints_consumed,
            first_step=frame_counter,
            clock=clock,
            pass_idx=round_idx,
        )
        frame_counter += len(perceived.frames)

        frame_of_cursor = {f.cursor: f.step_idx for f in perceived.frames}

        # ---- Phase B+C: the stops' grading, pipelined ----
        # PRODUCER (single thread): preps each stop in tour order (the
        # Examiner on the stop's marked views, the graph's checks). Prep is
        # serialised HERE by being single-threaded, so ExaminerMemory /
        # cross_pollinate_records stay cumulative with no race. It appends
        # the immutable StopPrep to ``ready`` as each lands.
        # CONSUMERS (one thread per alive rid): consume ``ready`` BY INDEX,
        # so every reasoner sees the SAME sequence of stops, each the moment
        # its prep lands. Each per-rid Reasoner chain stays strictly
        # sequential (its persistent-transcript invariant).
        # THE DEADLINE closes the round: it sets the round's cancel event,
        # which every call the round makes watches, so a call in flight is
        # cancelled on the wire and a prep or Reasoner round still running
        # writes nothing to the loop's state. The finalize and the Judge read
        # what had landed when it fired; a result in flight then is discarded
        # and counted in ``late_results``. A worker that raises closes the
        # round the same way, and its exception is the episode's.
        phase_bc_t0 = time.perf_counter()
        import threading as _threading

        alive_rids = sorted(search_loop.state.reasoner_alive_rids or set())

        # The round's cancel event, handed to every prep and Reasoner
        # round with its work, so one that starts after the round closed
        # finds it closed.
        round_cancel = _threading.Event()
        ready: list[Any] = []  # StopPrep, completion order
        produced_cursors: list[int] = []
        results: dict[tuple[str, int], tuple[Any, str | None]] = {}
        # Guards ``ready``, ``results``, ``in_flight`` and the closure.
        cv = _threading.Condition()
        producer_done = [False]
        closed = [False]
        in_flight: set[tuple[str, int]] = set()

        def _produce_stop(c: int) -> None:
            vp_l = feature_tour.viewpoints[c]
            key = (str(vp_l.fid), -1)
            with cv:
                if closed[0]:
                    return
                in_flight.add(key)
            t0 = time.perf_counter()
            try:
                prep = search_loop.advance_at_stop_prep(
                    stop_id=str(vp_l.fid),
                    pose_xy=(float(vp_l.xy[0]), float(vp_l.xy[1])),
                    alt_m=float(vp_l.altitude_m),
                    heading_deg=float(vp_l.heading_deg),
                    observations=list(vp_l.observations),
                    step_idx=int(c),
                    frame_idx=frame_of_cursor[int(c)],
                    operator_intel=episode.description,
                    cancel_event=round_cancel,
                )
            finally:
                clock.spent(c, "examine", t0)
                log.info("stop=%s %s", vp_l.fid, clock.line(c))
            with cv:
                in_flight.discard(key)
                if closed[0]:
                    return
                ready.append(prep)
                produced_cursors.append(c)
                cv.notify_all()

        def _producer() -> None:
            try:
                for c in sorted(frame_of_cursor):
                    _produce_stop(c)
            finally:
                # A producer that raised produces no more; the consumers
                # drain what landed and stop waiting.
                with cv:
                    producer_done[0] = True
                    cv.notify_all()

        def _consumer(rid: int) -> None:
            i = 0
            while True:
                with cv:
                    while i >= len(ready) and not producer_done[0]:
                        cv.wait()
                    if closed[0] or (i >= len(ready) and producer_done[0]):
                        return
                    prep = ready[i]
                    in_flight.add((prep.stop_id, rid))
                reply, packet = search_loop.advance_at_stop_reasoner_for_rid(
                    rid=rid, prep_record=prep, cancel_event=round_cancel
                )
                with cv:
                    in_flight.discard((prep.stop_id, rid))
                    if closed[0]:
                        return
                    if not (reply is None and packet is None):
                        results[(prep.stop_id, rid)] = (reply, packet)
                i += 1

        ex_bc = _cf.ThreadPoolExecutor(
            max_workers=1 + max(1, len(alive_rids)),
            thread_name_prefix="quick-par-bc",
        )
        try:
            prod_fut = ex_bc.submit(_producer)
            cons_futs = [ex_bc.submit(_consumer, h) for h in alive_rids]
            all_futs = [prod_fut, *cons_futs]
            done, not_done = _cf.wait(
                all_futs,
                timeout=float(cfg.stop_round_deadline_s),
                return_when=_cf.FIRST_EXCEPTION,
            )
            raised = next((f.exception() for f in done if f.exception() is not None), None)
            # Close the round and read what landed. Waking any consumer
            # parked on cv lets it observe the closure and exit rather
            # than block forever. The round's calls are cancelled under
            # cv, so no result lands between the two closures.
            with cv:
                round_cancel.set()
                closed[0] = True
                producer_done[0] = True
                cv.notify_all()
                landed_stops = list(ready)
                landed_results = dict(results)
                round_late = len(in_flight)
            late_results += round_late
            if raised is not None:
                # A worker's exception is the episode's: the round is
                # closed and its stragglers cancelled before it leaves.
                raise raised
            if not_done:
                log.warning(
                    "greedy B+C: %d workers did not finish within %.0fs; "
                    "proceeding with %d produced stops, discarding %d "
                    "result(s) in flight",
                    len(not_done),
                    float(cfg.stop_round_deadline_s),
                    len(landed_stops),
                    round_late,
                )
                for fut in not_done:
                    fut.cancel()
        finally:
            ex_bc.shutdown(wait=False, cancel_futures=True)

        n_with_dets = perceived.n_with_detections
        log.info(
            "greedy C round=%d done: %d stops produced, %d reasoners, "
            "%d frames in %.1fs (hyp_concurrent=%d, "
            "frames_with_detections=%d/%d, feed_order=%s)",
            round_idx,
            len(landed_stops),
            len(alive_rids),
            len(perceived.frames),
            time.perf_counter() - phase_bc_t0,
            max(1, len(alive_rids)),
            n_with_dets,
            len(perceived.frames),
            produced_cursors,
        )
        if n_with_dets == 0 and perceived.frames:
            log.warning(
                "every stop frame had n_det=0: SAM matched no concept to "
                "any scene on this tour, so the Judge sees reasoner "
                "record_evidence only. Check the concept union "
                "against what SAM can segment in this tile."
            )

        # End-of-tour finalize: once per produced stop, in completion
        # order. Folds per-rid replies + bumps stop_round_seq.
        for prep in landed_stops:
            sid = prep.stop_id
            replies_by_rid: dict[int, Any] = {}
            packets_by_rid: dict[int, str] = {}
            for rid in alive_rids:
                cell = landed_results.get((sid, rid))
                if cell is None:
                    continue
                reply, packet = cell
                if packet is not None:
                    packets_by_rid[rid] = packet
                if reply is not None:
                    replies_by_rid[rid] = reply
            search_loop.advance_at_stop_finalize(
                prep_record=prep,
                alive_h=alive_rids,
                replies_by_rid=replies_by_rid,
                packets_by_rid=packets_by_rid,
                workdir=workdir_env,
            )

        decision = judge_pass(
            search_loop=search_loop,
            state=state,
            episode=episode,
            workdir=workdir_env,
            pass_idx=round_idx,
        )
        if decision is None:
            break
        viewpoints_consumed = extend_tour(
            search_loop=search_loop,
            feature_tour=feature_tour,
            assets=assets,
            decision=decision,
            pass_idx=round_idx,
        )
        round_idx += 1

    phase_s = clock.sums()
    log.info(
        "quick-parallel: total sweep %.1fs over %d round(s); %d frames; %s",
        time.perf_counter() - sweep_t0,
        round_idx + 1,
        frame_counter,
        " ".join(f"{k}={v:.2f}" for k, v in phase_s.items()),
    )
    return phase_s, late_results
