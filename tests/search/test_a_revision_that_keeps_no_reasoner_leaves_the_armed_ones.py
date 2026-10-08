"""A revision whose compile keeps no Reasoner leaves the armed ones flying.

The flight harness keeps the tour being flown when a revision resolves no
stop; the Reasoners that planned it stay armed with it, alive, with their
stop history and the stop count, so the next stop still runs their round.
A first compile that keeps none arms what it returned, with none alive.
Vacuity floor: the first compile armed two alive Reasoners.
"""

from __future__ import annotations

from worlds.search import compile_turn
from worlds.search.loop_state import _State
from worlds.sws.graph.model import ObjectGraph


def _reasoner(rid: int) -> dict:
    return {"reasoner_id": rid, "_persistent_reasoner": object(),
            "tour_plan_observations": [{"target_fid": "buildings_1", "question_ids": [f"r{rid}::q1"]}],
            "questions": [{"id": f"r{rid}::q1", "kind": "leaf", "text": "Is it red?"}]}


def test_a_failed_revision_keeps_the_armed_reasoners():
    state = _State(runtime_graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    compile_turn.arm_reasoners(state, {"ensemble": {"alive_rids": [0, 1]}, "reasoners": [_reasoner(0), _reasoner(1)]},
                               instruction="find the car", turn=0)
    armed, alive = dict(state.reasoners), set(state.reasoner_alive_rids)
    assert alive == {0, 1}
    state.stop_round_seq = 1
    state.reasoner_stop_history[0].append({"stop": 0})
    compile_turn.arm_reasoners(state, {"ensemble": {"alive_rids": []}, "reasoners": [_reasoner(0)],
                                       "error": "Ask answered 400"}, instruction="the car is on the roof", turn=1)
    assert state.reasoners == armed and state.reasoner_alive_rids == alive
    assert state.stop_round_seq == 1 and state.reasoner_stop_history[0] == [{"stop": 0}]
    assert state.compile_seq == 1 and state.last_intel_text == "find the car"


def test_a_first_compile_that_keeps_none_arms_none_alive():
    state = _State(runtime_graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    compile_turn.arm_reasoners(state, {"ensemble": {"alive_rids": []}, "reasoners": [_reasoner(0)]},
                               instruction="find the car", turn=0)
    assert sorted(state.reasoners) == [0] and state.reasoner_alive_rids == set() and state.compile_seq == 0


def test_a_revision_continues_only_the_alive_reasoners():
    # Reasoner 1 came back with a conversation but Ask dropped it: armed, not
    # alive, and a revision does not continue it (as a resume arms only the
    # alive ones).
    state = _State(runtime_graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
    dropped = {**_reasoner(1), "dropped": True, "dropped_reason": "ask_invalid"}
    compile_turn.arm_reasoners(state, {"ensemble": {"alive_rids": [0]}, "reasoners": [_reasoner(0), dropped]},
                               instruction="find the car", turn=0)
    assert sorted(state.reasoners) == [0, 1] and state.reasoner_alive_rids == {0}
    reasoners, _plans = compile_turn.delta_reuse(state)
    assert sorted(reasoners) == [0]
    state.reasoner_alive_rids = set()
    assert compile_turn.delta_reuse(state) is None
