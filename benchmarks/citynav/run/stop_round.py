"""Phases B and C of a pass: the stop round (Algorithm 1, lines 9-10).

Algorithm 1, line 9: the *Examiner grades each observed object*; line 10:
the *Reasoners update evidence and rankings*. Paper §III-C, "Execution and
verification": grading is assigned to a single Examiner rather than to the
Reasoners, so every hypothesis is judged against the same observation by the
same standard; for each observed object the Examiner answers all questions
about it in one round, on up to two views in which the object's footprint
and the detected masks are drawn; each Reasoner then updates its leading
candidate, alternatives and evidence, treating the verdicts as weighted
evidence rather than as decisions.

A pass runs one round over its stops, pipelined:

  Phase B, one producer thread (:meth:`StopRound.examine_stops`): preps each
      stop in tour order, the Examiner on the stop's own marked frame and the
      graph's deterministic checks (``SearchLoop.advance_at_stop_prep``).
      Prep is serialised by being single-threaded, so the Examiner's memory
      and the cross-pollination records stay cumulative with no race.
  Phase C, one consumer thread per kept Reasoner
      (:meth:`StopRound.reason_over_stops`): each reads the landed preps BY
      INDEX, so every Reasoner sees the same sequence of stops, each the
      moment its prep lands, and its own chain of rounds stays strictly
      sequential (its persistent transcript).

The deadline (``stop_round_deadline_s``) closes the round: it sets the
round's cancel event, which every call the round makes watches, so a call in
flight is cancelled on the wire and a prep or Reasoner round still running
writes nothing to the loop's state. The finalize (:func:`finalize_stops`)
and the Judge read what had landed when it fired; a result in flight then is
discarded and counted late, and so is every stop the producer never
started. A worker that raises closes the round the same way, and its
exception is the episode's.

The executor shuts down without waiting, so a thread can outlive its round.
Every thread a round starts is handed that round's :class:`StopRound` and
reads and writes nothing else: a straggler can only ever find its own round,
closed, never the next pass's
(``tests/citynav/test_stop_round_deadline_discards_late_results.py``).
"""

from __future__ import annotations

import concurrent.futures as _cf
import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from benchmarks.citynav.run.pass_sweep import StopClock
    from benchmarks.citynav.run.perceive import PassPerception
    from worlds.search.feature_tour import FeatureTour

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LandedRound:
    """What a closed round landed: the stops' preps in completion order,
    each kept Reasoner's ``(reply, packet)`` per ``(stop_id, rid)``, the
    Reasoners the round ran, the cursors of the stops prepped, and how many
    results it never landed (``late``): each result in flight when it
    closed, and each stop the producer never started."""

    preps: list[Any]
    replies: dict[tuple[str, int], tuple[Any, str | None]]
    alive_rids: list[int]
    produced_cursors: list[int]
    late: int


class StopRound:
    """One pass's stop round: its cancel event, and everything its threads
    share, behind one condition variable. A round's threads are its bound
    methods, so each reads and writes only its own round."""

    def __init__(
        self,
        *,
        search_loop,
        feature_tour: FeatureTour,
        frame_of_cursor: dict[int, int],
        alive_rids: list[int],
        operator_intel: str,
        clock: StopClock,
    ) -> None:
        self._search_loop = search_loop
        self._feature_tour = feature_tour
        self._frame_of_cursor = frame_of_cursor
        self._alive_rids = alive_rids
        self._operator_intel = operator_intel
        self._clock = clock
        # Handed to every prep and Reasoner round with its work, so one that
        # starts after the round closed finds it closed.
        self.cancel = threading.Event()
        # Guards everything below.
        self._cv = threading.Condition()
        self._ready: list[Any] = []  # StopPrep, completion order
        self._produced_cursors: list[int] = []
        self._started_cursors: set[int] = set()
        self._results: dict[tuple[str, int], tuple[Any, str | None]] = {}
        self._in_flight: set[tuple[str, int]] = set()
        self._producer_done = False
        self._closed = False

    def examine_stops(self) -> None:
        """Phase B: prep every stop of the pass, in tour order."""
        try:
            for c in sorted(self._frame_of_cursor):
                self._examine_stop(c)
        finally:
            # A producer that raised produces no more; the consumers
            # drain what landed and stop waiting.
            with self._cv:
                self._producer_done = True
                self._cv.notify_all()

    def _examine_stop(self, c: int) -> None:
        """Prep the stop at tour cursor ``c`` at the pose and frame Phase A
        perceived it under, and land the prep unless the round closed."""
        vp_l = self._feature_tour.viewpoints[c]
        key = (str(vp_l.fid), -1)
        with self._cv:
            if self._closed:
                return
            self._in_flight.add(key)
            self._started_cursors.add(int(c))
        t0 = time.perf_counter()
        try:
            prep = self._search_loop.advance_at_stop_prep(
                stop_id=str(vp_l.fid),
                pose_xy=(float(vp_l.xy[0]), float(vp_l.xy[1])),
                alt_m=float(vp_l.altitude_m),
                heading_deg=float(vp_l.heading_deg),
                observations=list(vp_l.observations),
                step_idx=int(c),
                frame_idx=self._frame_of_cursor[int(c)],
                operator_intel=self._operator_intel,
                cancel_event=self.cancel,
            )
        finally:
            self._clock.spent(c, "examine", t0)
            log.info("stop=%s %s", vp_l.fid, self._clock.line(c))
        with self._cv:
            self._in_flight.discard(key)
            if self._closed:
                return
            self._ready.append(prep)
            self._produced_cursors.append(c)
            self._cv.notify_all()

    def reason_over_stops(self, rid: int) -> None:
        """Phase C for Reasoner ``rid``: its round at each landed stop, in
        the order the stops landed, until the producer is done and every
        landed stop is taken, or the round closes."""
        i = 0
        while True:
            with self._cv:
                while i >= len(self._ready) and not self._producer_done:
                    self._cv.wait()
                if self._closed or (i >= len(self._ready) and self._producer_done):
                    return
                prep = self._ready[i]
                self._in_flight.add((prep.stop_id, rid))
            reply, packet = self._search_loop.advance_at_stop_reasoner_for_rid(
                rid=rid, prep_record=prep, cancel_event=self.cancel
            )
            with self._cv:
                self._in_flight.discard((prep.stop_id, rid))
                if self._closed:
                    return
                if not (reply is None and packet is None):
                    self._results[(prep.stop_id, rid)] = (reply, packet)
            i += 1

    def close(self) -> LandedRound:
        """Close the round and read what landed. Waking any consumer parked
        on the condition lets it observe the closure and exit rather than
        block forever. The round's calls are cancelled under the condition,
        so no result lands between the cancel and the closure."""
        with self._cv:
            self.cancel.set()
            self._closed = True
            self._producer_done = True
            self._cv.notify_all()
            return LandedRound(
                preps=list(self._ready),
                replies=dict(self._results),
                alive_rids=self._alive_rids,
                produced_cursors=list(self._produced_cursors),
                late=len(self._in_flight)
                + len(set(self._frame_of_cursor) - self._started_cursors),
            )


def run_stop_round(
    *,
    search_loop,
    feature_tour: FeatureTour,
    perceived: PassPerception,
    operator_intel: str,
    clock: StopClock,
    deadline_s: float,
    pass_idx: int,
) -> LandedRound:
    """Phases B and C for one pass: a fresh :class:`StopRound` over the
    pass's perceived stops, its producer and one consumer per kept Reasoner
    run until they finish or the deadline closes the round. Returns what
    landed; a worker's exception is raised once the round is closed and its
    stragglers cancelled."""
    phase_bc_t0 = time.perf_counter()
    alive_rids = sorted(search_loop.state.reasoner_alive_rids or set())
    round_ = StopRound(
        search_loop=search_loop,
        feature_tour=feature_tour,
        # Each stop is graded against the frame Phase A perceived it under.
        frame_of_cursor={f.cursor: f.step_idx for f in perceived.frames},
        alive_rids=alive_rids,
        operator_intel=operator_intel,
        clock=clock,
    )
    ex_bc = _cf.ThreadPoolExecutor(
        max_workers=1 + max(1, len(alive_rids)),
        thread_name_prefix="quick-par-bc",
    )
    try:
        prod_fut = ex_bc.submit(round_.examine_stops)
        cons_futs = [ex_bc.submit(round_.reason_over_stops, h) for h in alive_rids]
        all_futs = [prod_fut, *cons_futs]
        done, not_done = _cf.wait(
            all_futs,
            timeout=float(deadline_s),
            return_when=_cf.FIRST_EXCEPTION,
        )
        raised = next((f.exception() for f in done if f.exception() is not None), None)
        landed = round_.close()
        if raised is not None:
            # A worker's exception is the episode's: the round is
            # closed and its stragglers cancelled before it leaves.
            raise raised
        if not_done:
            log.warning(
                "greedy B+C: %d workers did not finish within %.0fs; "
                "proceeding with %d produced stops, discarding %d "
                "result(s) in flight or never started",
                len(not_done),
                float(deadline_s),
                len(landed.preps),
                landed.late,
            )
            for fut in not_done:
                fut.cancel()
    finally:
        ex_bc.shutdown(wait=False, cancel_futures=True)

    n_frames = len(perceived.frames)
    log.info(
        "greedy C round=%d done: %d stops produced, %d reasoners, "
        "%d frames in %.1fs (hyp_concurrent=%d, "
        "frames_with_detections=%d/%d, feed_order=%s)",
        pass_idx,
        len(landed.preps),
        len(alive_rids),
        n_frames,
        time.perf_counter() - phase_bc_t0,
        max(1, len(alive_rids)),
        perceived.n_with_detections,
        n_frames,
        landed.produced_cursors,
    )
    if perceived.n_with_detections == 0 and perceived.frames:
        log.warning(
            "every stop frame had n_det=0: SAM matched no concept to "
            "any scene on this tour, so the Judge sees reasoner "
            "record_evidence only. Check the concept union "
            "against what SAM can segment in this tile."
        )
    return landed


def finalize_stops(*, search_loop, landed: LandedRound, workdir: str | None) -> None:
    """The end of a pass's stop round: each landed stop finalized, in
    completion order, with the replies that landed for it (the search loop
    folds them in and bumps ``stop_round_seq``)."""
    for prep in landed.preps:
        sid = prep.stop_id
        replies_by_rid: dict[int, Any] = {}
        packets_by_rid: dict[int, str] = {}
        for rid in landed.alive_rids:
            cell = landed.replies.get((sid, rid))
            if cell is None:
                continue
            reply, packet = cell
            if packet is not None:
                packets_by_rid[rid] = packet
            if reply is not None:
                replies_by_rid[rid] = reply
        search_loop.advance_at_stop_finalize(
            prep_record=prep,
            alive_rids=landed.alive_rids,
            replies_by_rid=replies_by_rid,
            packets_by_rid=packets_by_rid,
            workdir=workdir,
        )
