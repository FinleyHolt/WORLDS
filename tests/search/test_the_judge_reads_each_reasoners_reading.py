"""The Judge reads each alive Reasoner's reading of the instruction under its id.

Every Reasoner's receipt carries the target noun and habitat it read in the
instruction. The Judge's REASONERS' READING block lists each alive Reasoner's,
labelled as its ranked list is, so no one Reasoner's reading stands for all.
Driven through the loop's public seam against the loopback serve.
"""

from __future__ import annotations

from tests.wire import map_object, reasoner_record


def test_the_judge_lists_every_alive_reasoners_reading(engine):
    def reasoner(rid: int, noun: str, habitat: str = "") -> dict:
        leaf = {"id": f"r{rid}::q1", "kind": "leaf", "text": "is the roof red?",
                "referent_fid": "buildings_1", "attribute_axis": "other"}
        return reasoner_record(rid, target_noun=noun, target_habitat=habitat, questions=[leaf],
                               observations=[{"target_fid": "buildings_1",
                                              "question_ids": [f"r{rid}::q1"]}],
                               bindings=[{"name": noun, "status": "resolved",
                                          "candidates": [{"feature_id": "buildings_1",
                                                          "reason": "named"}]}])

    loop = engine([map_object("buildings_1", (10, 20))],
                  reasoners=[reasoner(0, "garage", "beside Oak Street"), reasoner(1, "shed")],
                  instruction="the garage with the red roof")
    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the garage with the red roof")

    (judged,) = engine.serve.user_texts("judge")
    reading = judged.split("REASONERS' READING", 1)[1].split("\n\n", 1)[0]
    assert reading.splitlines()[1:] == ["  r0: garage; beside Oak Street", "  r1: shed"]
