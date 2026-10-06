"""The Judge reads a Reasoner that ranked nothing at the stops by its pre-flight ranking.

A Reasoner that only ever carried on committed no ``record_evidence``, but
it did rank the target before takeoff: its tour-plan receipt's target
binding lists candidates best first, each with the reason the agent resolved
it. The target binding is the first resolved binding named for the target
noun, else the first resolved one, else the first that carries candidates at
all; a binding with no candidates, or one that is not a binding, is passed
over. The Judge reads that list as the Reasoner's ranking, tagged
``[preflight resolution]``, a candidate's rank its place in the receipt and
its reason the belief (the binding's own reason when it gives none), so a
quiet Reasoner still weighs in. A Reasoner that did rank at a stop is read by
its ranking.

Driven through the loop's public seam against the loopback serve. Vacuity
floor: one Reasoner recorded evidence at the stop and the others carried on.
"""

from __future__ import annotations

import re

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

BINDINGS = {
    # The resolved binding named for the target, past a resolved anchor; a
    # later one of the same name does not displace it. Junk candidates keep
    # their place in the receipt's order and are skipped.
    1: [{"name": "lot", "status": "resolved",
         "candidates": [{"feature_id": "buildings_1", "reason": "a lot"}]},
        {"name": "Garage", "status": "resolved", "reason": "brick",
         "candidates": [{"feature_id": "buildings_2", "reason": "the red roof"},
                        {"feature_id": "buildings_1", "co_equal_with_prev": True},
                        "not a candidate", {"feature_id": " "},
                        {"feature_id": "buildings_3", "reason": "the far one"}]},
        {"name": "garage", "status": "resolved",
         "candidates": [{"feature_id": "buildings_3", "reason": "a later reading"}]}],
    # No binding names the target: the first resolved one, past junk.
    2: ["not a binding", {"name": "depot", "status": "resolved", "candidates": []},
        {"name": "yard", "status": "unresolved",
         "candidates": [{"feature_id": "buildings_2", "reason": "seen from the road"}]},
        {"name": "shed", "status": "resolved",
         "candidates": [{"feature_id": "buildings_3", "reason": "the shed"}]}],
    # Nothing resolved: the first binding that carries candidates.
    3: [{"name": "yard", "status": "unresolved",
         "candidates": [{"feature_id": "buildings_2", "reason": "only a guess"}]}],
}


def _reasoner(rid: int) -> dict:
    leaf = {"id": f"r{rid}::q1", "kind": "leaf", "text": "is the roof red?",
            "referent_fid": "buildings_1", "attribute_axis": "other"}
    return reasoner_record(
        rid, target_noun="garage", questions=[leaf],
        observations=[{"target_fid": "buildings_1", "question_ids": [f"r{rid}::q1"]}],
        bindings=BINDINGS.get(rid, [{"name": "garage", "status": "resolved",
                                     "candidates": [{"feature_id": "buildings_1", "reason": "named"}]}]),
    )


def test_a_reasoner_that_only_carried_on_is_read_by_its_target_binding(engine):
    loop = engine([map_object("buildings_1", (10, 20)), map_object("buildings_2", (30, 40)),
                   map_object("buildings_3", (50, 60))],
                  reasoners=[_reasoner(rid) for rid in range(4)],
                  instruction="the garage with the red roof")
    serve = engine.serve
    serve.question, serve.commit_fid = "is the roof red?", "buildings_1"

    def rank_or_carry_on(body: dict) -> dict:
        if "r0::q1" in serve.user_texts("stop_round")[-1]:
            return serve.stop_round(body)
        return {"role": "assistant", "content": "nothing here moves my ranking"}

    serve.script["stop_round"] = rank_or_carry_on
    asked = ({"target_fid": "buildings_1", "question_ids": [f"r{rid}::q1" for rid in range(4)]},)
    _prep, replies = grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 21.0),
                                                    observations=asked), step_idx=0)
    assert [type(replies[r]).__name__ for r in range(4)] == ["RecordEvidenceReply"] + ["CarryOnReply"] * 3

    loop.judge_tour_end(operator_intel="the garage with the red roof")

    (judged,) = serve.user_texts("judge")
    ranked = judged.split("ALIVE HYPOTHESES' RANKED CANDIDATE LISTS", 1)[1]
    ranked = ranked.split("CROSS-HYPOTHESIS VERDICT DISAGREEMENTS", 1)[0]
    lists = dict(re.findall(r"\n  r(\d):(.*?)(?=\n  r\d:|\Z)", ranked, flags=re.S))
    assert lists["0"].startswith("\n    rank=0 fid=buildings_1 :: ") and "preflight" not in lists["0"]
    assert lists["1"].strip().splitlines() == [
        "[preflight resolution]",
        "    rank=0 fid=buildings_2 :: the red roof",
        "    rank=1 fid=buildings_1 (co-equal) :: brick",
        "    rank=4 fid=buildings_3 :: the far one",
    ]
    assert lists["2"].strip().splitlines() == [
        "[preflight resolution]", "    rank=0 fid=buildings_3 :: the shed"]
    assert lists["3"].strip().splitlines() == [
        "[preflight resolution]", "    rank=0 fid=buildings_2 :: only a guess"]
