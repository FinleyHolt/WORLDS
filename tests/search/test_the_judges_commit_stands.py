"""The Judge's commit stands while extensions remain.

A commit the Judge makes with a terse rationale, beside a same-class
neighbour, under an instruction that names a colour, is the Judge's answer:
it lands as ``commit_path: judge`` and no second pass is requested on its
behalf. Vacuity floor: every condition a second-pass guard could key on
holds here (extensions left, a vacuous rationale, a discriminating word in
the instruction, a same-class neighbour within 80 m).
"""

from __future__ import annotations

from types import SimpleNamespace

from tests.wire import answer, map_object
from worlds.search import SearchLoopConfig


def _ranked(loop, verdicts=()) -> None:
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="a building", question_verdicts=list(verdicts),
    )]}


def test_a_terse_commit_beside_a_same_class_neighbour_is_the_judges(tmp_path, engine):
    loop = engine([map_object("buildings_1", (10, 20), half=1), map_object("buildings_2", (10, 30), half=1)],
                  cfg=SearchLoopConfig(judge_max_extensions=2))
    _ranked(loop, [SimpleNamespace(question_id="r0::q1", verdict="unknown", evidence="red roof not seen")])
    engine.serve.script["judge"] = lambda body: answer(
        {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "n/a"})

    decision = loop.judge_tour_end(operator_intel="the red building", workdir=tmp_path)

    (judged,) = engine.serve.user_texts("judge")
    assert "Extensions used: 0/2. 2 request_second_pass remain." in judged
    assert "Neighbours of buildings_1 within 80 m:" in judged and "buildings_2" in judged
    assert decision["terminal"] == "submit_final_target"
    assert decision["target_fid"] == "buildings_1" and decision["commit_path"] == "judge"
    assert engine.serve.roles() == ["judge"]
    assert loop.snapshot().confirmed_target_xy == (41.0, 21.0)


def test_the_judges_own_commit_names_its_tier_with_no_workdir(engine):
    loop = engine([map_object("buildings_1", (10, 20), half=1)])
    _ranked(loop)
    engine.serve.script["judge"] = lambda body: answer(
        {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "the roof"})
    decision = loop.judge_tour_end(operator_intel="the building", workdir=None)
    assert decision["commit_path"] == "judge"
