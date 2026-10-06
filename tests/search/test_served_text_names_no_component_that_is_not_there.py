"""No served text names a component the pipeline does not have.

The Ground packet described category search traversing a "Stage-1.5 IS-A
graph" a "union builder" declared, and the slowest Reasoner setting a
per-turn wall clock (the compile keeps the first plans to finish and cancels
the rest); Ask called the concept union "Stage-1.5"; ``record_evidence``
promised "no per-stop lock and no tour-tail revise"; the Judge read of a
"parser", a "runtime ObjectGraph", a "PARSER DECOMPOSITION", of every
Reasoner firing ``record_evidence`` at every stop (a Reasoner that recorded
none is shown its pre-flight ranking) and of "the structured tool the next
turn requests" (it replies once, with a JSON object); Interpret told the
model a single guess "discards the parser's job". Vacuity floor: each text
still says what does happen.
"""

from __future__ import annotations

import json

from worlds.search.reasoning import judge, packets


def _flat(text: str) -> str:
    return " ".join(text.split())


def _judge_served() -> str:
    blocks = judge.JudgeBlocks(
        operator_intel="the red car", reasoners_reading={0: "car; beside Timet"},
        alive_reasoner_candidates={0: [{"target_fid": "buildings_1", "rank": 0,
                                        "prose_belief": "named", "source": "preflight_resolution"}]},
        neighbours_block="  (none)")
    return _flat(judge._JUDGE_SYSTEM_PROMPT + judge.build_judge_user_message(
        blocks, allow_extension=True, extensions_so_far=0, max_extensions=2))


def test_ground_names_no_is_a_graph_and_no_wall_clock():
    tools = _flat(packets.build_tools_packet())
    for stale in ("IS-A", "Stage-1.5", "union builder", "slowest reasoner", "per-turn wall clock"):
        assert stale not in tools, stale
    assert "the compile keeps the first plans to finish and cancels the rest" in tools


def test_ask_names_the_concept_union_as_what_it_is():
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"])
        + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA))
    assert "Stage-1.5" not in ask
    assert "the concept union (every Reasoner's Stage-1 ``sam_concepts``, pooled)" in ask


def test_record_evidence_promises_no_lock_it_never_had():
    description = packets.RECORD_EVIDENCE_TOOL["function"]["description"]
    assert "per-stop lock" not in description and "tour-tail" not in description
    assert "late evidence can dethrone an early winner" in description


def test_the_judge_reads_only_what_it_is_given():
    served = _judge_served()
    for stale in ("parser", "ObjectGraph", "PARSER DECOMPOSITION", "Every alive reasoner fired",
                  "structured tool", "next turn", "Stage-2"):
        assert stale not in served, stale
    for said in ("REASONERS' READING", "Structured World State neighbours",
                 "or its preflight ranking when it recorded none",
                 "Reply with the JSON object the schema requires, after </think>."):
        assert said in served, said


def test_interpret_names_what_the_stops_and_the_judge_are_for():
    intel = _flat(packets.build_intel_packet("find the red car", "grid 10x10"))
    assert "parser's job" not in intel and "examiner + reasoner" not in intel
    assert "Forcing one guess here does at parse time what the stops and the Judge are for." in intel
