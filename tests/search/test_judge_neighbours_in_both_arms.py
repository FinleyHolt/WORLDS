"""The Judge reads the graph around the candidates in both arms.

The paper's No-Examiner arm removes the Examiner and nothing else, so the
Judge's RUNTIME NEIGHBOURS block is built the same way in both: around every
candidate a Reasoner ranks (rank 0 and the alternatives), plus, when the
Examiner ran, every object it named. Vacuity floor: without the Examiner
the block still lists the detection beside the Reasoners' rank-1 candidate,
and with it the block also covers the object the Examiner named.
"""

from __future__ import annotations


import pytest

from tests.wire import _tool_call, answer, grade_stop, map_object, reasoner_record
from worlds.search import SearchLoopConfig
from worlds.search.feature_tour import TourViewpoint


def _ranking(qid_of: dict[str, list[str]]):
    """A stop-round answer: the Reasoner whose question the packet carries
    ranks its list, leader first."""

    def rank(body: dict) -> dict:
        packet = body["messages"][-1]["content"]
        (fids,) = [fids for qid, fids in qid_of.items() if qid in packet]
        args = {"rationale": "ranked",
                "leader": {"target_fid": fids[0], "prose_belief": "first", "question_verdicts": []},
                "alternatives": [{"target_fid": f, "prose_belief": "next", "question_verdicts": []}
                                 for f in fids[1:]]}
        return {"role": "assistant", "content": "", "tool_calls": [_tool_call("record_evidence", args)]}

    return rank


def _neighbours(serve) -> str:
    (judged,) = serve.user_texts("judge")
    return judged.split("RUNTIME NEIGHBOURS:", 1)[1].split("EXTENSION POLICY:", 1)[0]


def _reasoner(rid: int) -> dict:
    leaf = {"id": f"r{rid}::q1", "kind": "leaf", "text": "is the roof red?", "referent_fid": "buildings_1"}
    return reasoner_record(rid, target_noun="building", questions=[leaf],
                           observations=[{"target_fid": "buildings_1", "question_ids": [f"r{rid}::q1"]}])


@pytest.mark.parametrize("examiner_enabled", [False, True])
def test_the_neighbours_block_covers_every_ranked_candidate(engine, examiner_enabled):
    loop = engine([map_object("buildings_1", (10, 10), half=1), map_object("buildings_2", (200, 200), half=1),
                   map_object("detected_3", (205, 205), cls="car", half=1, provenance="detected"),
                   map_object("buildings_4", (400, 400), half=1),
                   map_object("detected_5", (402, 402), cls="car", half=1, provenance="detected")],
                  reasoners=[_reasoner(0)], grid_shape=(500, 500),
                  cfg=SearchLoopConfig(examiner_enabled=examiner_enabled))
    serve = engine.serve
    serve.script["stop_round"] = _ranking({"r0::q1": ["buildings_1", "buildings_2"]})
    serve.script["verdict"] = lambda body: answer({
        "reasoning": "the one beyond is the operator's", "predicates_passed": [], "predicates_failed": [],
        "predicates_unknown": ["is the roof red?"], "confidence": 0.6, "satisfying_fid": "buildings_4"})
    asked = ({"target_fid": "buildings_1", "question_ids": ["r0::q1"]},)
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(21.0, 21.0), observations=asked), workdir=engine.workdir, step_idx=0)
    serve.script["judge"] = lambda body: answer(
        {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"})
    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the building")

    block = _neighbours(serve)
    assert "Neighbours of buildings_1" in block and "Neighbours of buildings_2" in block
    assert "detected_3" in block
    assert ("Neighbours of buildings_4" in block) is examiner_enabled
    assert ("detected_5" in block) is examiner_enabled


def test_the_neighbours_block_leads_with_every_reasoners_rank_zero(engine):
    """The prompt bound trims the block from its end, so it is ordered by
    rank across the Reasoners: every rank 0 before any alternative."""
    loop = engine([map_object(fid, (10 + 20 * i, 10), half=1)
                   for i, fid in enumerate(("buildings_1", "buildings_2", "buildings_3"))],
                  reasoners=[_reasoner(0), _reasoner(1)], cfg=SearchLoopConfig(examiner_enabled=False))
    serve = engine.serve
    serve.script["stop_round"] = _ranking({"r0::q1": ["buildings_1", "buildings_2"], "r1::q1": ["buildings_3"]})
    asked = ({"target_fid": "buildings_1", "question_ids": ["r0::q1", "r1::q1"]},)
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(21.0, 21.0), observations=asked), workdir=engine.workdir, step_idx=0)
    serve.script["judge"] = lambda body: answer(
        {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"})
    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the building")
    heads = [line.split(" within")[0].split()[-1] for line in _neighbours(serve).splitlines()
             if line.startswith("  Neighbours of")]
    assert heads == ["buildings_1", "buildings_3", "buildings_2"]
