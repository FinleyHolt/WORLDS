"""A flight mission opens over the real search loop and lands its row.

The ordering test drives a stub engine; this one builds what ``start``
builds -- the block's assets, its graph, the segmenter, a real
``SearchLoop`` -- with only the disk and the model faked, so a signature the
harness calls stale fails here instead of on the airfield. Vacuity floor: the
compile is reached once and the row lands with the mission's id.
"""

from __future__ import annotations

from types import SimpleNamespace

import benchmarks.flight.harness as H
from benchmarks.flight.harness import FlightHarness
from benchmarks.citynav.run.episode import WorldBounds
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop
from worlds.sws.graph.model import ObjectGraph


def test_start_opens_a_mission_and_end_lands_its_row(tmp_path, monkeypatch):
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    assets = SimpleNamespace(
        map_name="birmingham_block_1",
        bounds=WorldBounds(x_min=0.0, y_min=0.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, scene=[], grid_shape=(50, 50), base_features={},
    )
    monkeypatch.setattr(H, "load_block_assets", lambda map_name, cell_size_m: assets)
    monkeypatch.setattr(H, "load_graph", lambda stem: graph)
    monkeypatch.setattr(
        H, "make_perception",
        lambda cfg: SimpleNamespace(concept_provider=ReasonerUnionConceptProvider()),
    )
    monkeypatch.setattr(H, "attach_mask_cache", lambda *a, **k: None)
    compiled: list[str] = []
    monkeypatch.setattr(
        SearchLoop, "update_compile",
        lambda self, **kw: compiled.append(kw["instruction"]),
    )

    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(
        cell_size_m=2.0, perception_resume_mask_cache=False, altitude_m=125.0,
        altitude_cap_m=200.0, sensor=None,
        success_radius_m=20.0,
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
