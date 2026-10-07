"""The harnesses close a pass through the loop's public seam.

The bench's post-sweep forced choice and a flight that ends with no commit
both count every Judge extension as spent, so the next Judge call offers
only ``submit_final_target``; they read the alive Reasoners the same way.
Spending raises the count to the config's cap, from wherever the Judge's
own requests left it, and spending again changes nothing.
"""

from __future__ import annotations

from types import SimpleNamespace

from tests.wire import answer, map_object, reasoner_record
from worlds.search import SearchLoopConfig


def _reasoner(rid: int) -> dict:
    leaf = {"id": f"r{rid}::q1", "kind": "leaf", "text": "is the roof red?", "referent_fid": "buildings_1"}
    return reasoner_record(rid, target_noun="building", questions=[leaf],
                           observations=[{"target_fid": "buildings_1", "question_ids": [leaf["id"]]}])


def test_spending_raises_the_count_to_the_cap_and_never_lowers_it(engine):
    loop = engine([map_object("buildings_1", (10, 20)), map_object("buildings_2", (30, 40))],
                  reasoners=[_reasoner(rid) for rid in (3, 0, 2)],
                  cfg=SearchLoopConfig(judge_max_extensions=2))
    serve = engine.serve
    assert loop.judge_max_extensions == 2 and loop.alive_reasoner_ids() == [0, 2, 3]
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="the roof", question_verdicts=[])]}
    serve.script["judge"] = lambda body: answer({
        "terminal": "request_second_pass", "target_fid": "buildings_1", "rationale": "unsure",
        "reason": "look at the other one", "viewpoints_to_revisit": [{"target_fid": "buildings_2"}]})
    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the red roof")  # one extension spent

    loop.spend_judge_extensions()
    loop.spend_judge_extensions()  # spending what is spent changes nothing
    serve.script["judge"] = serve.judge
    decision = loop.judge_tour_end(workdir=engine.workdir, operator_intel="the red roof")
    assert "Extension cap reached (2/2)" in serve.user_texts("judge")[-1]
    assert decision["terminal"] == "submit_final_target"
