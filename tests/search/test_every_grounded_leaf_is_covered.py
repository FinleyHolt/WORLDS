"""Every leaf with a grounded referent is covered by a tour stop.

The sensor is a nadir, north-up view, so a leaf asks about an object and the
planner places a top-down view over it; nothing about the view is the
Reasoner's to choose. The Ask schema once made the model author a per-leaf
``view_spec`` (band, cardinal face, view-from anchor, range hint) the
planner never read, and a leaf whose spec was all sentinel was silently left
without a stop. Vacuity floor: the two leaves sit 300 m apart, so one stop
cannot cover both and each needs its own.
"""

from __future__ import annotations

import json

import numpy as np

from worlds.search.reasoning import stage_prompts
from worlds.search.reasoning.tour_synth import (
    Observation,
    ReasonerPlan,
    TourSynthesizerConfig,
    synthesize_tour,
)
from worlds.sws.graph.model import MapObject, ObjectGraph

_CELL_M = 2.0
_BOUNDS = (0.0, 0.0, 400.0, 400.0)


def _node(fid: str, r: int, c: int) -> MapObject:
    cells = np.asarray([[r, c], [r, c + 1], [r + 1, c], [r + 1, c + 1]], dtype=np.int32)
    return MapObject(
        id=fid, class_name="buildings", name=None, tags={}, centroid=(r, c),
        bbox=(r, c, r + 1, c + 1), cell_count=4, orientation=None, cells=cells,
    )


def _leaf(qid: str, ref: str) -> dict:
    return {"id": qid, "parent_id": None, "kind": "leaf", "text": "is the roof red?",
            "referent_fid": ref, "objects_to_mask": [ref], "attribute_axis": "colour",
            "expected_sam_classes": [], "composition_rule": None, "children_weights": None}


def test_each_grounded_leaf_gets_a_stop_over_its_object():
    graph = ObjectGraph(
        nodes={"buildings_0": _node("buildings_0", 10, 10), "buildings_1": _node("buildings_1", 160, 160)},
        edges={}, cell_size_m=_CELL_M,
    )
    plan = ReasonerPlan(
        h_index=0,
        observations=[
            Observation(target_fid="buildings_0", question_ids=["r0::q0"], priority=0.6),
            Observation(target_fid="buildings_1", question_ids=["r0::q1"], priority=0.4),
        ],
        questions=[_leaf("r0::q0", "buildings_0"), _leaf("r0::q1", "buildings_1")],
    )
    stops = synthesize_tour(
        plans=[plan], runtime_graph=graph, start_xy=(0.0, 0.0), bounds=_BOUNDS,
        cell_size_m=_CELL_M, cfg=TourSynthesizerConfig(altitude_m=60.0), start_altitude_m=60.0,
    )
    covered = sorted(leaf["leaf_id"] for stop in stops for leaf in stop.leaves)
    assert covered == ["r0::q0", "r0::q1"] and len(stops) == 2


def test_the_ask_schema_and_prompts_carry_no_view_request():
    served = json.dumps(stage_prompts.SUBMIT_TOUR_PLAN_SCHEMA) + stage_prompts.build_tour_plan_packet(
        expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"], sam_concept_union=["car"],
    )
    for word in ("view_spec", "view_intent", "view_face", "view_from_fid", "range_hint", "band"):
        assert word not in served, word
