"""The graph's checks at a stop run over the kept Reasoners only.

The compile returns every Reasoner that holds a conversation, the ones the
broken filter rejected included; only the first M valid plans are kept
(``reasoner_alive_rids``), and the rounds and the Judge read that set. The
sweep reads it too, so a rejected Reasoner's objects and leaves are never
checked and never reach a kept Reasoner's stop packet. Arming a later
compile replaces the question forests with that compile's.
"""

from __future__ import annotations

import threading

from tests.wire import map_object
from worlds.search import compile_turn, examination
from worlds.search.loop_state import _State
from worlds.sws.graph import attach_mask_cache
from worlds.sws.graph.model import ObjectGraph


def _leaf(rid: int) -> dict:
    return {"id": f"r{rid}::q1", "kind": "leaf", "text": "Is it west of the depot?",
            "referent_fid": "buildings_1", "attribute_axis": "spatial_relation",
            "expected_sam_classes": []}


def _reasoner(rid: int, target: str) -> dict:
    return {"reasoner_id": rid, "_persistent_reasoner": object(),
            "tour_plan_observations": [{"target_fid": target, "question_ids": [f"r{rid}::q1"]}],
            "questions": [_leaf(rid)]}


def _compile(kept: list[int], reasoners: list[dict]) -> dict:
    return {"ensemble": {"alive_rids": kept}, "reasoners": reasoners}


def test_a_rejected_reasoners_objects_and_leaves_are_not_swept():
    graph = ObjectGraph(nodes={n.id: n for n in (
        map_object("buildings_0", (50, 20)), map_object("buildings_1", (50, 50)),
        map_object("buildings_2", (30, 20)))}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (100, 100))
    state = _State(runtime_graph=graph)
    # Reasoner 1 holds a conversation but its plan was rejected.
    compile_turn.arm_reasoners(state, _compile([0], [_reasoner(0, "buildings_0"), _reasoner(1, "buildings_2")]),
                               instruction="the building west of the depot", turn=0)

    def world_xy(fid: str) -> tuple[float, float]:
        r, c = graph.nodes[fid].centroid
        return (c * 2.0, r * 2.0)

    n = examination.sweep_stop(state, threading.Lock(), frame_idx=0,
                               cancel_event=threading.Event(), world_xy=world_xy)
    swept = {(r["candidate_fid"], r["question_id"]) for r in state.cross_pollinate_records}
    assert n == 1 and swept == {("buildings_0", "r0::q1")}


def test_arming_a_later_compile_replaces_the_question_forests():
    state = _State(runtime_graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    compile_turn.arm_reasoners(state, _compile([0, 1], [_reasoner(0, "a"), _reasoner(1, "b")]), instruction="x", turn=0)
    compile_turn.arm_reasoners(state, _compile([2], [_reasoner(2, "c")]), instruction="y", turn=1)
    assert sorted(state.reasoner_questions) == [2]
