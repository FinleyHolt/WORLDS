"""Past the stop-round deadline, the finalize and the Judge read what had landed.

A Reasoner round still in flight at the deadline can land later, while the
stops are being finalized. The finalize reads the stops and replies that had
landed at the deadline, the round in flight then is discarded when it lands,
and the sweep counts it. Here the round for the second stop is held past
the deadline and released from inside the first stop's finalize, which
waits for it to land and its thread to end before it returns. Vacuity
floor: both stops are finalized.

A thread still in flight at the deadline outlives its round, and the next
pass runs a round of its own; the straggler can reach only its own, closed
round, so it lands nothing in the next one and takes none of its stops.
"""

from __future__ import annotations

import threading
import types

from worlds.search.feature_tour import TourViewpoint


def test_a_round_in_flight_at_the_deadline_is_discarded_and_counted(monkeypatch, sweep):
    class Loop(sweep.Loop):
        def __init__(self) -> None:
            super().__init__(alive={0})
            self.release = threading.Event()
            self.straggler: threading.Thread | None = None
            self.finalized: list[tuple[str, dict]] = []

        def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
            if prep_record.stop_id == "stop_001":
                self.straggler = threading.current_thread()
                self.release.wait(5.0)
            return f"reply@{prep_record.stop_id}", None

        def advance_at_stop_finalize(self, *, prep_record, replies_by_rid, **_kw) -> None:
            self.finalized.append((prep_record.stop_id, dict(replies_by_rid)))
            if prep_record.stop_id == "stop_000":
                # The straggler lands its result, and its thread ends, while
                # the finalize is still reading.
                self.release.set()
                self.straggler.join(5.0)
                assert not self.straggler.is_alive()

    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    loop = Loop()
    _phase_s, late = sweep(loop, [
        TourViewpoint(fid="stop_000", xy=(10.0, 20.0), altitude_m=90.0, heading_deg=0.0),
        TourViewpoint(fid="stop_001", xy=(40.0, 50.0), altitude_m=90.0, heading_deg=0.0),
    ], stop_round_deadline_s=1.0, grid_shape=(10, 10))
    assert loop.finalized == [("stop_000", {0: "reply@stop_000"}), ("stop_001", {})]
    assert late == 1


def test_a_straggler_from_one_round_takes_nothing_from_the_next(monkeypatch, sweep):
    """A round's executor shuts down without waiting, so a Reasoner round
    still in flight at the deadline returns later, while the next pass runs
    its own round. The straggler holds only its own round's state: it finds
    that round closed and stops, so it lands no result and takes no stop of
    the next round. Here the first round's Reasoner round on ``stop_000``
    ignores its cancel event and is held past the deadline; the Judge asks
    for a second pass over two objects, and the straggler is released while
    the second round preps its first stop. Vacuity floor: the straggler was
    in flight at the first deadline and returned during the second round."""

    class Loop(sweep.Loop):
        def __init__(self) -> None:
            super().__init__(alive={0})
            self.runtime_graph = types.SimpleNamespace(nodes={
                "buildings_1": types.SimpleNamespace(centroid=(10.0, 20.0)),
                "buildings_2": types.SimpleNamespace(centroid=(30.0, 40.0)),
            })
            self.release = threading.Event()
            self.straggler: threading.Thread | None = None
            self.straggler_back = threading.Event()
            self.lock = threading.Lock()
            self.events: list[threading.Event] = []
            self.rounds: list[tuple[str, int]] = []
            self.finalized: list[tuple[str, dict]] = []
            self.decisions = [
                {"terminal": "request_second_pass", "viewpoints_to_revisit": [
                    {"target_fid": "buildings_1"}, {"target_fid": "buildings_2"}]},
                None,
            ]

        def _round_of(self, cancel_event) -> int:
            """Which round handed out ``cancel_event``: 0, 1, ... in the
            order the rounds first called."""
            with self.lock:
                if not any(e is cancel_event for e in self.events):
                    self.events.append(cancel_event)
                return next(i for i, e in enumerate(self.events) if e is cancel_event)

        def advance_at_stop_prep(self, *, stop_id, **_kw):
            if stop_id == "stop_001":  # the second round's first stop
                self.release.set()
                self.straggler_back.wait(5.0)
            return types.SimpleNamespace(stop_id=stop_id)

        def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
            n = self._round_of(cancel_event)
            with self.lock:
                self.rounds.append((prep_record.stop_id, n))
            if prep_record.stop_id == "stop_000":
                self.straggler = threading.current_thread()
                self.release.wait(5.0)  # deaf to its cancel: held past the deadline
                self.straggler_back.set()
            elif prep_record.stop_id == "stop_002":
                # The second round stays open behind its last stop until the
                # straggler has landed and its thread ended.
                self.straggler.join(5.0)
                assert not self.straggler.is_alive()
            return f"reply@{prep_record.stop_id}", None

        def advance_at_stop_finalize(self, *, prep_record, replies_by_rid, **_kw) -> None:
            self.finalized.append((prep_record.stop_id, dict(replies_by_rid)))

        def judge_tour_end(self, **_kw):
            return self.decisions.pop(0)

    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    loop = Loop()
    _phase_s, late = sweep(loop, [
        TourViewpoint(fid="stop_000", xy=(10.0, 20.0), altitude_m=90.0, heading_deg=0.0),
    ], stop_round_deadline_s=1.0, grid_shape=(50, 50))
    for t in threading.enumerate():
        if t.name.startswith("quick-par-bc"):
            t.join(5.0)

    assert loop.straggler_back.is_set() and late == 1
    # Each stop's Reasoner round ran once, in its own round: the straggler
    # took no stop of the second round.
    assert sorted(loop.rounds) == [("stop_000", 0), ("stop_001", 1), ("stop_002", 1)]
    assert loop.finalized == [
        ("stop_000", {}),
        ("stop_001", {0: "reply@stop_001"}),
        ("stop_002", {0: "reply@stop_002"}),
    ]


def test_a_stop_the_producer_never_reached_is_counted_late(monkeypatch, sweep):
    """An Examiner slower than the deadline allows: the stops the producer
    never started are dropped like the one in flight (never examined, never
    finalized, never seen by a Reasoner), and every one of them is counted,
    not only the one in flight. Vacuity floor: most stops were dropped."""

    class Loop(sweep.Loop):
        def __init__(self) -> None:
            super().__init__(alive={0})
            self.finalized: list[str] = []

        def advance_at_stop_prep(self, *, stop_id, cancel_event, **_kw):
            cancel_event.wait(0.15)
            return types.SimpleNamespace(stop_id=stop_id)

        def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
            return f"reply@{prep_record.stop_id}", None

        def advance_at_stop_finalize(self, *, prep_record, replies_by_rid, **_kw) -> None:
            self.finalized.append(prep_record.stop_id)

    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    loop = Loop()
    stops = [TourViewpoint(fid=f"stop_{i:03d}", xy=(10.0 + i, 20.0), altitude_m=90.0, heading_deg=0.0)
             for i in range(6)]
    _phase_s, late = sweep(loop, stops, stop_round_deadline_s=0.25, grid_shape=(10, 10))
    dropped = len(stops) - len(loop.finalized)
    assert dropped >= 3 and late == dropped
