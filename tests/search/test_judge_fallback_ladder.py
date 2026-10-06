"""When the Judge gives no valid answer, the ladder runs in the paper's order.

"If the Judge returns no valid identifier, it is re-run under tighter
constraints, then the candidate the Reasoners agree on most is taken, then
the best-ranked candidate before flight." In code: the Judge, a re-judge
whose ``target_fid`` is restricted to the groundable candidates, the rank-0
consensus, the ground walk, the pre-flight binding, the first grounded
question-tree leaf. Each tier stamps its own ``commit_path``. The re-judge
answers before the consensus does: here it names the Reasoners' rank-1
candidate, which the consensus would never pick. The Judge's answers come
from the loopback serve, one that never parses through every repair turn.
Vacuity floor: every tier is reached by exactly one case below, and the
Judge's own call went unanswered in each.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.wire import answer, map_object, response_schema


def _belief(fid: str, rank: int) -> SimpleNamespace:
    return SimpleNamespace(target_fid=fid, rank=rank, prose_belief="", question_verdicts=[])


def _loop(engine, ranked: list[str], binding: list[str], leaf: str):
    loop = engine([map_object(fid, (10, 10 + 5 * i), half=1)
                   for i, fid in enumerate(("buildings_1", "buildings_2", "buildings_3", "buildings_4"))])
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [_belief(fid, rank) for rank, fid in enumerate(ranked)]}
    loop.state.reasoner_finalized = {0: {"tour_plan_receipt": {"bindings": [
        {"status": "resolved", "candidates": [{"feature_id": fid} for fid in binding]},
    ]}}}
    loop.state.reasoner_questions = {0: [{"id": "r0::q1", "kind": "leaf", "referent_fid": leaf}]}
    return loop


@pytest.mark.parametrize("ranked, binding, leaf, rejudge, fid, path", [
    (["buildings_1", "buildings_2"], [], "", "buildings_2", "buildings_2",
     "judge_unanswered:reasoned_constrained"),
    (["buildings_1", "buildings_2"], [], "", None, "buildings_1",
     "judge_unanswered:rank0_consensus"),
    (["gone_1", "buildings_2"], [], "", None, "buildings_2",
     "judge_unanswered:rank0_then_groundwalk"),
    (["gone_1"], ["gone_2", "buildings_3"], "buildings_4", None, "buildings_3",
     "judge_unanswered:preflight_binding"),
    (["gone_1"], ["gone_2"], "buildings_4", None, "buildings_4",
     "judge_unanswered:preflight_leaf"),
])
def test_a_judge_that_raises_takes_the_ladder_in_order(
    tmp_path, engine, ranked, binding, leaf, rejudge, fid, path,
):
    loop = _loop(engine, ranked, binding, leaf)
    calls: list[str] = []

    def judge(body: dict) -> dict:
        constrained = "enum" in response_schema(body)["properties"]["target_fid"]
        calls.append("constrained" if constrained else "judge")
        if constrained and rejudge is not None:
            return answer({"terminal": "submit_final_target", "target_fid": rejudge, "rationale": "r"})
        return answer("I would pick the building, probably.")  # never parses, through every repair

    engine.serve.script["judge"] = judge

    decision = loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)

    assert calls[0] == "judge"
    assert (decision["target_fid"], decision["commit_path"]) == (fid, path)
    assert loop.snapshot().confirmed_target_xy is not None
