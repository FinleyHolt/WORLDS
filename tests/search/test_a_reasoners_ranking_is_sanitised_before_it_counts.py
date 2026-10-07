"""A Reasoner's ranking is checked before it counts, and repaired when it cannot.

``tool_choice="auto"`` engages no grammar on a tool's arguments, so the stop
round reads ``record_evidence`` itself (§III-C, Algorithm 1 line 10). A call
with no rationale, no leader object, or a leader the graph does not ground
(or with no belief) is demoted: taken back out of the history and answered
with a ``[Repair]`` turn naming what to fix, and the round goes on. In an
accepted call an alternative that is not a candidate, names no object, an
object the graph does not ground or no belief is dropped, the rest keeping
their place in the list; a verdict must cite one of the Reasoner's own leaves
(an id that drifted by a trailing token is recovered when exactly one leaf
fits), a level of the five-point scale and its evidence. An empty turn is
repaired once and ends the round the second time; a round that only looks
things up ends at its tool-turn cap; a lookup repeated with the same
arguments is answered with the result it already had.

Each case is the Reasoner's round at a stop against the loopback serve;
what it records is read off the ranking the Judge reads and ``stop_round.json``.
"""

from __future__ import annotations

import json

from tests.wire import _tool_call, grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint
from worlds.search.stop_round import candidate_belief_to_dict

LEAVES = [
    {"id": f"r0::{q}", "kind": "leaf", "text": text, "referent_fid": "buildings_1"}
    for q, text in (("q_roof", "is the roof flat?"), ("q_roof_red", "is the roof red?"),
                    ("q_lot", "is it beside a lot?"))
]
ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q_roof"]}


def _round(engine, answers: list):
    """One stop's round, the Reasoner answering ``answers`` in turn (a
    ``record_evidence`` argument dict, a tool call, a list of tool calls
    made at once, or a text turn)."""
    loop = engine([map_object("buildings_1", (10, 20)), map_object("buildings_2", (30, 40))],
                  reasoners=[reasoner_record(0, target_noun="building", questions=LEAVES,
                                             observations=[ASKED])])
    turns = iter(answers)

    def answer(body: dict) -> dict:
        turn = next(turns)
        if isinstance(turn, str):
            return {"role": "assistant", "content": turn, "reasoning_content": "hm"}
        if isinstance(turn, list):  # several tool calls in one turn
            return {"role": "assistant", "content": "", "tool_calls": turn}
        if "function" in turn:  # a tool call
            return {"role": "assistant", "content": "", "tool_calls": [turn]}
        return {"role": "assistant", "content": "", "tool_calls": [_tool_call("record_evidence", turn)]}

    engine.serve.script["stop_round"] = answer
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 21.0), observations=(ASKED,)), step_idx=0,
               workdir=engine.workdir)
    ranking = [candidate_belief_to_dict(c) for c in loop.state.reasoner_candidates.get(0) or []]
    evidence = {"leader": ranking[0] if ranking else None, "alternatives": ranking[1:]}
    stop = json.loads((engine.workdir / "compile" / "turn_0000" / "stop_000" / "stop_round.json").read_text())
    return evidence, stop["replies"]["0"], engine.serve.bodies("stop_round")


def _leader(fid: str, verdicts=()) -> dict:
    return {"target_fid": fid, "prose_belief": "the flat roof", "question_verdicts": list(verdicts)}


def _repair(body: dict) -> str:
    """The latest ``[Repair]`` turn a request carries."""
    return [str(m.get("content")) for m in body["messages"]
            if m.get("role") == "user" and "[Repair]" in str(m.get("content"))][-1]


def test_a_demoted_ranking_is_repaired_and_the_next_one_counts(engine):
    verdicts = [
        {"question_id": "r0::q_lot_full", "verdict": "weakly_supports", "evidence": "a lot to the east"},
        {"question_id": "r0::q_roof_red_tile", "verdict": "neutral", "evidence": "two leaves fit"},
        {"question_id": "r1::q_lot", "verdict": "neutral", "evidence": "another reasoner's leaf"},
        {"question_id": "r0::q_roof", "verdict": "maybe", "evidence": "not a level"},
        {"question_id": "r0::q_roof_red", "verdict": "weakly_supports", "evidence": " "},
        {"verdict": "neutral", "evidence": "cites no leaf"},
        "not a verdict",
        {"question_id": "r0::q_roof", "verdict": "strongly_supports", "evidence": "flat at the stop"},
    ]
    alternatives = ["not a candidate", {"target_fid": ""}, {"target_fid": "buildings_99", "prose_belief": "x"},
                    {"target_fid": "buildings_2", "prose_belief": ""},
                    {"target_fid": "buildings_2", "prose_belief": "the other building", "question_verdicts": []}]
    evidence, reply, bodies = _round(engine, [
        {"leader": _leader("buildings_1"), "alternatives": []},                       # no rationale
        {"rationale": "it is the one", "leader": "buildings_1", "alternatives": []},  # no leader object
        {"rationale": "it is the one", "leader": _leader("buildings_99"), "alternatives": []},
        "",                                                                           # an empty turn
        {"rationale": "it is the one", "leader": _leader("buildings_1", verdicts), "alternatives": alternatives},
    ])

    assert reply["kind"] == "record_evidence" and len(bodies) == 5
    assert "record_evidence has no ``rationale``" in _repair(bodies[1])
    assert "record_evidence has no ``leader`` object" in _repair(bodies[2])
    assert ("Grounded fids: buildings_1, or any id a lookup returns\nOffending fids: buildings_99"
            in _repair(bodies[3]))
    assert "returned no committed output" in _repair(bodies[4])
    assert "fire ``record_evidence`` with your current best ranked candidates" in _repair(bodies[4])
    # Each demoted call was taken back: no request after it carries it.
    assert all('"record_evidence"' not in json.dumps(b["messages"][-1]) for b in bodies[1:])

    leader = evidence["leader"]
    assert leader["target_fid"] == "buildings_1" and leader["rank"] == 0
    assert [(v["question_id"], v["verdict"]) for v in leader["question_verdicts"]] == [
        ("r0::q_lot", "weakly_supports"), ("r0::q_roof", "strongly_supports")]
    assert leader["question_verdicts"][1]["evidence"] == "flat at the stop"
    assert [(a["target_fid"], a["rank"]) for a in evidence["alternatives"]] == [("buildings_2", 5)]


def test_a_second_empty_turn_ends_the_round(engine):
    evidence, reply, bodies = _round(engine, ["", ""])
    assert (reply["kind"], reply["note"]) == ("carry_on", "empty_turns_capped") and len(bodies) == 2
    assert evidence["leader"] is None


def test_a_round_that_only_looks_things_up_ends_at_its_cap(engine):
    lookups = [_tool_call("get_feature_context", {"feature_id": fid})
               for fid in ("buildings_1", "buildings_2")] * 3
    evidence, reply, bodies = _round(engine, lookups)
    assert (reply["kind"], reply["note"]) == ("carry_on", "max_tool_turns_capped") and len(bodies) == 6


def test_a_repeated_lookup_is_answered_with_the_result_it_had(engine):
    same = _tool_call("search_features", {"query": "building"})
    evidence, reply, bodies = _round(engine, [same, dict(same, id="call_again"),
                                              {"rationale": "it is the one", "leader": _leader("buildings_1")}])
    repaired = _repair(bodies[2])
    assert "You re-issued tool call(s) you already executed at this stop" in repaired
    assert "fire ``record_evidence`` or carry on" in repaired and "cached result:" in repaired
    assert evidence["leader"]["target_fid"] == "buildings_1"


def test_a_demoted_ranking_beside_a_lookup_takes_back_the_ranking_alone(engine):
    """The model ranks and looks something up in one turn; the ranking has
    no rationale. Its call and acknowledgement are taken back, the lookup's
    call and answer stay."""
    demoted = _tool_call("record_evidence", {"leader": _leader("buildings_1"), "alternatives": []})
    lookup = _tool_call("search_features", {"query": "building"})
    evidence, reply, bodies = _round(engine, [[demoted, lookup],
                                              {"rationale": "it is the one", "leader": _leader("buildings_1")}])
    later = bodies[1]["messages"]
    called = {tc["id"] for m in later for tc in m.get("tool_calls") or []}
    answered = {m["tool_call_id"] for m in later if m.get("role") == "tool"}
    assert lookup["id"] in called and lookup["id"] in answered
    assert demoted["id"] not in called and demoted["id"] not in answered
    assert "record_evidence has no ``rationale``" in _repair(bodies[1])
    assert reply["kind"] == "record_evidence" and evidence["leader"]["target_fid"] == "buildings_1"


def test_a_second_demotion_replaces_the_first_repair(engine):
    """A demoted call is taken back out of the history, so the next repair
    follows the last one directly; it replaces it rather than piling up."""
    _, _, bodies = _round(engine, [
        {"leader": _leader("buildings_1"), "alternatives": []},                       # no rationale
        {"rationale": "it is the one", "leader": _leader("buildings_99"), "alternatives": []},
        {"rationale": "it is the one", "leader": _leader("buildings_1"), "alternatives": []},
    ])
    repairs = [m["content"] for m in bodies[2]["messages"]
               if m.get("role") == "user" and str(m.get("content")).startswith("[Repair]")]
    assert len(repairs) == 1 and "Offending fids: buildings_99" in repairs[0]
