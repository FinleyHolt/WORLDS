"""A class check speaks for its referent and the candidates that ask it.

A non-spatial leaf is checked against the labels segmented on its referent,
which says nothing about any other object. Its record hangs under the
referent and under the candidates whose observations ask the leaf (a fact
about an anchor seen beside the target), never under another candidate: a
leaf asking whether candidate A is a red car must not show candidate B
passing it. A spatial leaf's check is each candidate's own geometry and
stays per candidate.
"""

from __future__ import annotations

import threading

from tests.wire import map_object
from worlds.search import compile_turn, examination
from worlds.search.loop_state import _State
from worlds.search.reasoning import cross_pollinate
from worlds.sws.graph.model import ObjectGraph


def _leaf(qid: str, text: str, ref: str, axis: str, expected: list[str]) -> dict:
    return {"id": qid, "kind": "leaf", "text": text, "referent_fid": ref, "attribute_axis": axis,
            "expected_sam_classes": expected}


LEAVES = [
    _leaf("r0::q1", "Is it a red car?", "detected_0", "colour", ["red car"]),
    _leaf("r0::q2", "Is it a red car?", "detected_1", "colour", ["red car"]),
    _leaf("r0::q3", "Are cars parked on the lot?", "parking_0", "class", ["car"]),
    _leaf("r0::q4", "Is it west of the lot?", "parking_0", "spatial_relation", []),
]
OBSERVATIONS = [
    {"target_fid": "detected_0", "question_ids": ["r0::q1", "r0::q3", "r0::q4"]},
    {"target_fid": "detected_1", "question_ids": ["r0::q2", "r0::q4"]},
]


def test_a_class_record_hangs_under_its_referent_and_the_candidate_that_asks_it(monkeypatch):
    graph = ObjectGraph(nodes={n.id: n for n in (
        map_object("detected_0", (50, 20), cls="car", provenance="detected"),
        map_object("detected_1", (60, 20), cls="car", provenance="detected"),
        map_object("parking_0", (55, 50), cls="parking"))}, edges={}, cell_size_m=2.0)
    state = _State(runtime_graph=graph)
    compile_turn.arm_reasoners(state, {"alive_rids": [0], "ensemble": {"alive_rids": [0]}, "reasoners": [
        {"reasoner_id": 0, "_persistent_reasoner": object(), "tour_plan_observations": OBSERVATIONS,
         "questions": LEAVES}]}, instruction="the red car west of the lot")
    covering = {"detected_0": {"red car"}, "detected_1": {"blue car"}, "parking_0": {"car"}}
    monkeypatch.setattr(cross_pollinate, "classes_covering_objects", lambda graph, labels: covering)

    def world_xy(fid: str) -> tuple[float, float]:
        r, c = graph.nodes[fid].centroid
        return (c * 2.0, r * 2.0)

    examination.sweep_stop(state, threading.Lock(), stop_id="stop_000", frame_idx=0,
                           cancel_event=threading.Event(), world_xy=world_xy)
    swept = {(r["candidate_fid"], r["question_id"]): r["match_score"] for r in state.cross_pollinate_records}
    assert {k: v for k, v in swept.items() if k[1] != "r0::q4"} == {
        ("detected_0", "r0::q1"): 1.0, ("detected_1", "r0::q2"): 0.0, ("detected_0", "r0::q3"): 1.0}
    # The spatial leaf is checked on each candidate's own position.
    assert {k[0] for k in swept if k[1] == "r0::q4"} == {"detected_0", "detected_1"}
