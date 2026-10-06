"""Past the stop-round deadline, the finalize and the Judge read what had landed.

A Reasoner round still in flight at the deadline can land later, while the
stops are being finalized. The finalize reads the stops and replies that had
landed at the deadline, the round in flight then is discarded when it lands,
and the sweep counts it. Here the round for the second stop is held past the deadline and
released from inside the first stop's finalize, so it lands while the
finalize is still reading. Vacuity floor: both stops are finalized.
"""

from __future__ import annotations

import threading
import time

from worlds.search.feature_tour import TourViewpoint


def test_a_round_in_flight_at_the_deadline_is_discarded_and_counted(monkeypatch, sweep):
    class Loop(sweep.Loop):
        def __init__(self) -> None:
            super().__init__(alive={0})
            self.release = threading.Event()
            self.finalized: list[tuple[str, dict]] = []

        def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
            if prep_record.stop_id == "stop_001":
                self.release.wait(5.0)
            return f"reply@{prep_record.stop_id}", None

        def advance_at_stop_finalize(self, *, prep_record, replies_by_rid, **_kw) -> None:
            self.finalized.append((prep_record.stop_id, dict(replies_by_rid)))
            if prep_record.stop_id == "stop_000":
                self.release.set()
                time.sleep(0.3)

    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    loop = Loop()
    _phase_s, late = sweep(loop, [
        TourViewpoint(fid="stop_000", xy=(10.0, 20.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
        TourViewpoint(fid="stop_001", xy=(40.0, 50.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
    ], stop_round_deadline_s=0.2, grid_shape=(10, 10))
    assert loop.finalized == [("stop_000", {0: "reply@stop_000"}), ("stop_001", {})]
    assert late == 1
