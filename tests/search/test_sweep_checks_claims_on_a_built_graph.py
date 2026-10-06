"""The sweep's deterministic checks read the graph the bake builds.

The paper's spatial claims are "answered by geometric computation on the
graph, independently of the vision model", in every arm. The sweep places a
node by its centroid cell, the tile origin and the cell size, as every other
reader of the graph does, and reads bearings on the same compass Find and
Inspect report; a class claim is checked against the labels of the objects
segmented at the stop that cover the claim's referent. Here the graph comes
from ``build_object_graph`` over a tiny prior: a park north of a building,
and a lot with a car segmented on it at this stop. Vacuity floor: each claim
yields exactly one record, both full matches, and a second stop re-deriving
the same findings adds none.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.loop_state import StopPerception
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache, build_object_graph, upsert_detected_batch
from worlds.sws.graph.model import MapObject

GRID = (60, 60)


def _block(r0: int, r1: int, c0: int, c1: int) -> list[list[int]]:
    return [[r, c] for r in range(r0, r1) for c in range(c0, c1)]


def _loop() -> tuple[SearchLoop, str]:
    features = {
        "buildings": [{"cells": _block(30, 35, 22, 29), "building": "yes"}],
        # The park's rows are larger: it is north of the building.
        "leisure": [{"cells": _block(49, 60, 20, 31), "leisure": "park"}],
        "parking": [{"cells": _block(40, 55, 40, 55), "amenity": "parking"}],
    }
    graph = build_object_graph(features, cell_size_m=2.0, grid_shape=GRID)
    attach_mask_cache(graph, GRID, features=features)
    car = MapObject(
        id="sam_pending_1", class_name="pois", name="car", tags={"label": "car"},
        centroid=(45, 45), bbox=(44, 44, 46, 47), cell_count=12, orientation=None,
        provenance="detected", confidence=0.9,
    )
    (car_id,) = upsert_detected_batch(graph, [car], grid_shape=GRID, cells_hints=[_block(44, 47, 44, 48)])
    world = WorldState(grid_domain=GridDomain(height=GRID[0], width=GRID[1], cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(1000.0, 2000.0), tile_name="t",
        base_features=features, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_status = {0: "alive"}
    loop.state.reasoner_questions = {0: [
        {"id": "r0::q1", "kind": "leaf", "text": "Is it south of the park?",
         "referent_fid": "leisure_0", "attribute_axis": "spatial_relation"},
        {"id": "r0::q2", "kind": "leaf", "text": "Are cars parked on the lot?",
         "referent_fid": "parking_0", "attribute_axis": "class", "expected_sam_classes": ["car"]},
    ]}
    loop.state.reasoner_observations = {0: [
        {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r0::q2"]},
    ]}
    loop.state.perception_by_step = {
        step: StopPerception(frames=None, corners=None,
                             masks={car_id: {"wedge_idx": 0, "mask": None, "label": "car"}})
        for step in (0, 1)
    }
    return loop, car_id


def test_a_spatial_and_a_class_claim_each_yield_a_record():
    loop, _car = _loop()
    added = loop._run_cross_pollination_sweep(stop_id="stop_000", frame_idx=0, cancel_event=threading.Event())

    records = {r["question_id"]: r for r in loop.state.cross_pollinate_records}
    assert added == 2 and set(records) == {"r0::q1", "r0::q2"}
    spatial, cls = records["r0::q1"], records["r0::q2"]
    assert spatial["candidate_fid"] == "buildings_0" and spatial["match_score"] == 1.0
    assert "outcome=match" in spatial["evidence_summary"] and "dist=44m" in spatial["evidence_summary"]
    assert cls["match_score"] == 1.0 and "car" in cls["evidence_summary"]

    again = loop._run_cross_pollination_sweep(stop_id="stop_001", frame_idx=1, cancel_event=threading.Event())
    assert again == 0 and len(loop.state.cross_pollinate_records) == 2
