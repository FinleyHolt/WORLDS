"""A flight mission opens over the real search loop and lands its row.

The ordering test drives a stub engine; this one builds what ``start``
builds, through the bench's own setup (``load_block_graph``,
``start_engine``): the block's assets, its graph, the segmenter, a real
``SearchLoop``, with only the disk and the model faked (``stub_block``), so a
signature the harness calls stale fails here instead of on the airfield.
Vacuity floor: the compile is reached once and the row lands with the
mission's id.
"""

from __future__ import annotations

from types import SimpleNamespace

from benchmarks.flight.harness import FlightHarness
from worlds.search import SearchLoop


def test_start_opens_a_mission_and_end_lands_its_row(tmp_path, monkeypatch, stub_block):
    stub_block()
    compiled: list[str] = []
    monkeypatch.setattr(
        SearchLoop, "update_compile",
        lambda self, **kw: compiled.append(kw["instruction"]),
    )

    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(
        altitude_m=125.0,
        altitude_cap_m=200.0, sensor=None,
        success_radius_m=20.0, sam={},
    )
    h.out_root = tmp_path
    h.compiler = SimpleNamespace(workdir=None)
    h.mission = None
    h.on_transcript = None

    tour = h.start(instruction="find the car", map_name="birmingham_block_1",
                   start_xy=(10.0, 20.0), episode_id="m::1#0")
    assert compiled == ["find the car"]
    assert tour.stops == [] and isinstance(h.mission.search_loop, SearchLoop)
    row = h.end("abort")
    assert row["episode_id"] == "m::1#0" and h.mission is None
