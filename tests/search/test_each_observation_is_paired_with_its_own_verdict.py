"""Each observation at a stop is listed with its own Examiner verdict, or none.

The Examiner answers an observation only when it asks a question the loop's
question forests hold (or is a Judge's look, whose reason is the one
predicate). Every observation is still listed in the stop
packet, so the Reasoners see what the stop was for; one that asked nothing
the Examiner could answer is listed with an empty verdict, and every other
with the verdict on its own object. An observation can ask a question no
forest holds when its tour outlives the forest it was planned from (a
follow-on compile re-armed the Reasoners, say); its neighbour's verdict must
not slide onto it.

Read off the stop's prep and the Reasoner's packet, through the loop's
public seam against the loopback serve.
"""

from __future__ import annotations

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

LEAVES = [{"id": f"r0::q{i}", "kind": "leaf", "text": f"is buildings_{i} red?",
           "referent_fid": f"buildings_{i}"} for i in (1, 2, 3)]


def _graded(engine, observations):
    loop = engine([map_object(f"buildings_{i}", (10, 10 * i)) for i in (1, 2, 3)],
                  reasoners=[reasoner_record(0, target_noun="building", questions=LEAVES,
                                             observations=[{k: o[k] for k in ("target_fid", "question_ids")}
                                                           for o in observations])],
                  instruction="the red building")
    engine.serve.commit_fid = "buildings_1"
    prep, _ = grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 41.0), observations=tuple(observations)),
                         workdir=engine.workdir, step_idx=0, operator_intel="the red building")
    return [(e["observation"]["target_fid"], e["verdict"].get("candidate_fid"))
            for e in prep.observations_with_verdicts]


def test_an_observation_that_asks_nothing_is_listed_with_no_verdict(engine):
    paired = _graded(engine, [
        {"target_fid": "buildings_1", "question_ids": ["r0::q1"]},
        {"target_fid": "buildings_2", "question_ids": []},
        {"target_fid": "buildings_3", "question_ids": ["r0::q3"]},
    ])
    assert paired == [("buildings_1", "buildings_1"), ("buildings_2", None), ("buildings_3", "buildings_3")]


def test_a_question_no_forest_holds_takes_no_neighbours_verdict(engine):
    paired = _graded(engine, [
        {"target_fid": "buildings_1", "question_ids": ["r0::q_gone"]},
        {"target_fid": "buildings_2", "question_ids": ["r0::q2"]},
    ])
    assert paired == [("buildings_1", None), ("buildings_2", "buildings_2")]
    (packet,) = engine.serve.user_texts("stop_round")
    first, second = packet.split("observation 1:", 1)
    assert "verdict_confidence" not in first.split("observation 0:", 1)[1]
    assert "verdict_confidence=0.85" in second


def test_a_judges_look_is_paired_like_any_other(engine):
    paired = _graded(engine, [
        {"target_fid": "buildings_1", "question_ids": []},
        {"target_fid": "buildings_3", "question_ids": ["judge::buildings_3"],
         "judge_asked": "is that the red one?"},
    ])
    assert paired == [("buildings_1", None), ("buildings_3", "buildings_3")]


def test_a_judges_look_grades_only_the_judges_ask(engine):
    _graded(engine, [{"target_fid": "buildings_3", "question_ids": ["judge::buildings_3"],
                      "judge_asked": "is that the red one?"}])
    (examine,) = engine.serve.user_texts("examine")
    predicates = examine.split("REQUIRED PREDICATES:", 1)[1].split("\n\n", 1)[0]
    assert "is that the red one?" in predicates and "the red building" not in predicates
