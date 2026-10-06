"""A tour stop asks every question the Reasoners put to its object, once, and the runner flies it so.

Tour synthesis (Algorithm 1 line 5) covers every grounded leaf with a nadir
view and folds the leaves one stop covers into one observation per object:
its question ids are every leaf's on that object, most urgent first, its
priority the most urgent leaf's, its operator words the first that name
any. A leaf whose observation names a pose, not an object, is asked about
its referent. The stops are ordered as the shortest open path from the
start and renamed in that order, and the tour the compiler writes is the
tour the runner reads back (``FeatureTour.from_tour_json``), observation for
observation.
"""

from __future__ import annotations

import numpy as np

from worlds.search.feature_tour import FeatureTour
from worlds.search.reasoning.tour_synth import (
    Observation,
    ReasonerPlan,
    TourSynthesizerConfig,
    synthesize_tour,
    write_tour_json,
)
from worlds.sws.graph.model import MapObject, ObjectGraph


def _node(fid: str, r: int, c: int) -> MapObject:
    cells = np.asarray([[r, c], [r, c + 1], [r + 1, c], [r + 1, c + 1]], dtype=np.int32)
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=(r, c),
                     bbox=(r, c, r + 1, c + 1), cell_count=4, orientation=None, cells=cells)


def _leaf(qid: str, ref: str) -> dict:
    return {"id": qid, "parent_id": None, "kind": "leaf", "text": f"{qid}?", "referent_fid": ref,
            "attribute_axis": "colour", "expected_sam_classes": [], "composition_rule": None,
            "children_weights": None}


def test_each_object_is_asked_once_per_stop_and_the_runner_reads_it_back(tmp_path):
    graph = ObjectGraph(nodes={"buildings_0": _node("buildings_0", 10, 10),
                               "buildings_1": _node("buildings_1", 160, 160)},
                        edges={}, cell_size_m=2.0)
    plans = [
        ReasonerPlan(h_index=0, observations=[
            Observation(target_fid="buildings_0", question_ids=["r0::q0"], priority=0.6, intel_target="the red one"),
            Observation(target_fid="buildings_0", question_ids=["r0::q1"], priority=0.9),
        ], questions=[_leaf("r0::q0", "buildings_0"), _leaf("r0::q1", "buildings_0")]),
        ReasonerPlan(h_index=1, observations=[
            Observation(target_fid="buildings_0", question_ids=["r1::q2"], priority=0.3),
            Observation(target_fid="buildings_1", question_ids=["r1::q3"], priority=0.5),
            Observation(target_fid=None, target_pose=(321.0, 321.0), question_ids=["r1::q4"], priority=0.7),
        ], questions=[_leaf("r1::q2", "buildings_0"), _leaf("r1::q3", "buildings_1"),
                      _leaf("r1::q4", "buildings_1")]),
    ]
    stops = synthesize_tour(plans=plans, runtime_graph=graph, start_xy=(0.0, 0.0),
                            bounds=(0.0, 0.0, 400.0, 400.0), cell_size_m=2.0,
                            cfg=TourSynthesizerConfig(altitude_m=60.0), start_altitude_m=60.0)
    assert [s.stop_id for s in stops] == ["stop_000", "stop_001"]
    near, far = stops
    ((obs_near,), (obs_far,)) = (near.observations, far.observations)
    assert (obs_near.target_fid, obs_near.question_ids, obs_near.priority, obs_near.intel_target) == (
        "buildings_0", ["r0::q1", "r0::q0", "r1::q2"], 0.9, "the red one")
    assert (obs_far.target_fid, obs_far.question_ids, obs_far.priority) == (
        "buildings_1", ["r1::q4", "r1::q3"], 0.7)

    workdir = tmp_path / "attempt"
    write_tour_json(stops, workdir / "compile" / "turn_0000" / "tour.json", header={"turn": 0})
    flown = FeatureTour.from_tour_json(workdir)
    assert [vp.fid for vp in flown.viewpoints] == ["stop_000", "stop_001"]
    assert [vp.xy for vp in flown.viewpoints] == [(s.pose[0], s.pose[1]) for s in stops]
    assert [vp.altitude_m for vp in flown.viewpoints] == [60.0, 60.0]
    assert list(flown.viewpoints[0].observations) == [{
        "target_fid": "buildings_0", "target_pose": None, "question_ids": ["r0::q1", "r0::q0", "r1::q2"],
        "priority": 0.9, "intel_target": "the red one"}]
