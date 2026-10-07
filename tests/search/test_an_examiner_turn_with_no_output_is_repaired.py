"""An Examiner turn with no text and no tool call is repaired, then given up on.

A grading turn that spent its budget inside ``<think>`` returns nothing on
the visible channel. The Examiner is sent the empty-turn ``[Repair]`` and
asked again; after ``MAX_EXAMINER_EMPTY_RESPONSES`` such turns in a row it
stops querying and commits its verdict on what it has. Driven through the
loop's public seam against the loopback serve.
"""

from __future__ import annotations

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint
from worlds.search.reasoning.examiner_agent import MAX_EXAMINER_EMPTY_RESPONSES
from worlds.search.reasoning.repair_turns import EXAMINER_EMPTY_REPAIR

ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}
LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is it red?", "referent_fid": "buildings_1"}
EMPTY = {"role": "assistant", "content": "", "reasoning_content": "thinking until the budget ran out"}


def _grade(engine, answers):
    loop = engine([map_object("buildings_1", (10, 20))],
                  reasoners=[reasoner_record(0, target_noun="building", questions=[LEAF],
                                             observations=[ASKED])])
    engine.serve.commit_fid = "buildings_1"
    turns, done = iter(answers), engine.serve.script["examine"]
    engine.serve.script["examine"] = lambda body: next(turns, None) or done(body)
    prep, _ = grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 21.0), observations=(ASKED,)),
                         step_idx=0, workdir=engine.workdir)
    (entry,) = prep.observations_with_verdicts
    return entry["verdict"], engine.serve.bodies("examine")


def _last_user(body: dict) -> str:
    return str([m for m in body["messages"] if m.get("role") == "user"][-1]["content"])


def test_an_empty_turn_is_repaired_and_the_next_one_grades(engine):
    verdict, bodies = _grade(engine, [EMPTY])
    assert len(bodies) == 2 and _last_user(bodies[1]) == f"[Repair] {EXAMINER_EMPTY_REPAIR}"
    assert verdict["candidate_fid"] == "buildings_1" and len(engine.serve.bodies("verdict")) == 1


def test_empty_turns_in_a_row_end_the_querying_and_the_verdict_still_commits(engine):
    verdict, bodies = _grade(engine, [EMPTY] * 10)
    assert len(bodies) == MAX_EXAMINER_EMPTY_RESPONSES == 3
    assert verdict["candidate_fid"] == "buildings_1"
    assert len(engine.serve.bodies("verdict")) == 1
