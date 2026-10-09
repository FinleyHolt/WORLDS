"""The sweep's deterministic checks read the graph ``build_object_graph`` builds.

The paper's spatial claims are "answered by geometric computation on the
graph, independently of the vision model", in every arm. The sweep places a
node by its centroid cell, the tile origin and the cell size, as every other
reader of the graph does, and reads bearings on the same compass Find and
Inspect report; a class claim is checked against the labels of the objects
segmented at the stop that cover the claim's referent. Here the graph is
baked by ``build_object_graph`` from a tiny prior: a park north of a
building, and a lot a car is segmented on at each of two stops; the checks
are read off the Reasoner's stop packets. Vacuity floor: each claim yields
exactly one record, both full matches, and a second stop re-deriving the
same findings adds none. Each stop's ``stop_round.json`` keeps the records
its own sweep added (``sweep_records``), the checks a reader scores per arm.
"""

from __future__ import annotations

import json

import numpy as np

from tests.wire import perceive_stop, reasoner_record

GRID = (60, 60)


def _block(r0: int, r1: int, c0: int, c1: int) -> list[list[int]]:
    return [[r, c] for r in range(r0, r1) for c in range(c0, c1)]


FEATURES = {
    "buildings": [{"cells": _block(30, 35, 22, 29), "building": "yes"}],
    # The park's rows are larger: it is north of the building.
    "leisure": [{"cells": _block(49, 60, 20, 31), "leisure": "park"}],
    "parking": [{"cells": _block(40, 55, 40, 55), "amenity": "parking"}],
}
LEAVES = [
    {"id": "r0::q1", "kind": "leaf", "text": "Is it south of the park?",
     "referent_fid": "leisure_0", "attribute_axis": "spatial_relation"},
    {"id": "r0::q2", "kind": "leaf", "text": "Are cars parked on the lot?",
     "referent_fid": "parking_0", "attribute_axis": "class", "expected_sam_classes": ["car"]},
]


def _sweep_rows(packet: str) -> list[str]:
    return [line.strip() for line in packet.splitlines() if line.strip().startswith("sweep qid=")]


def test_a_spatial_and_a_class_claim_each_yield_a_record(engine):
    loop = engine(features=FEATURES, origin=(1000.0, 2000.0), grid_shape=GRID,
                  reasoners=[reasoner_record(0, target_noun="building", questions=LEAVES, observations=[
                      {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r0::q2"]}])])
    engine.serve.commit_fid = "buildings_0"
    car = np.zeros((100, 100), dtype=bool)
    car[45:55, 45:55] = True  # on the lot, at its centre
    for step in (0, 1):
        perceive_stop(loop, step, [("car", car, 0.9)], center_xy=(1095.0, 2095.0), half_m=30.0,
                      tile=engine.tile)

    preps = [loop.advance_at_stop_prep(stop_id=f"stop_00{k}", pose_xy=(1095.0, 2095.0), alt_m=90.0,
                                       heading_deg=0.0, observations=[], step_idx=k, frame_idx=k)
             for k in (0, 1)]
    for prep in preps:
        loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=prep)

    first, second = (_sweep_rows(p) for p in engine.serve.user_texts("stop_round"))
    spatial, cls = first
    assert spatial.startswith("sweep qid=r0::q1") and "match=1.00" in spatial
    assert "outcome=match" in spatial and "dist=44m" in spatial
    assert cls.startswith("sweep qid=r0::q2") and "match=1.00" in cls and "sam_class_hit" in cls
    # The second stop re-derives the same findings and adds none.
    assert [p.sweep_records_seen for p in preps] == [2, 2] and second == first
    for prep in preps:
        loop.advance_at_stop_finalize(prep_record=prep, replies_by_rid={}, workdir=engine.workdir)
    kept = [json.loads(p.read_text())["sweep_records"]
            for p in sorted(engine.workdir.glob("compile/turn_*/stop_*/stop_round.json"))]
    assert kept == [[
        {"candidate_fid": "buildings_0", "question_id": "r0::q1", "referent_fid": "leisure_0",
         "attribute_axis": "spatial_relation", "match_score": 1.0},
        {"candidate_fid": "buildings_0", "question_id": "r0::q2", "referent_fid": "parking_0",
         "attribute_axis": "class", "match_score": 1.0},
    ], []]
