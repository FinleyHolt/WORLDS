"""A Judge's request for another pass reaches the next pass, counted once.

``request_second_pass`` keeps the objects the graph places (a named object
the map lacks is dropped), counts one extension and leaves the request for
the next pass's stop packets (Algorithm 1 line 14): at the stop the extension
appends (``feature_tour.apply_judge_extension``), every Reasoner reads the
Judge's reason and the object it asked about, and the Judge's next call says
how many extensions it has spent and how many remain. A commit then closes the
request: a later packet carries none.

Driven through the loop's public seam against the loopback serve, the stop
appended by the runner's own extension step. Vacuity floor: the Judge was
called twice and the Reasoner answered at both stops.
"""

from __future__ import annotations

import json

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import FeatureTour, TourViewpoint, apply_judge_extension

REASON = "the second building's roof was never seen"


def _second_pass_then_commit(serve):
    def answer(body: dict) -> dict:
        if len(serve.bodies("judge")) > 1:
            return serve.judge(body)
        request = {"terminal": "request_second_pass", "target_fid": "buildings_1",
                   "rationale": "one roof is unseen", "reason": REASON,
                   "viewpoints_to_revisit": [
                       {"target_fid": "buildings_9", "rationale": "a building the map lacks"},
                       {"target_fid": "buildings_2", "rationale": "is its roof red?"}]}
        return {"role": "assistant", "content": json.dumps(request), "reasoning_content": "look"}

    return answer


def test_the_request_reaches_the_next_stop_and_the_count_reaches_the_judge(engine):
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
            "referent_fid": "buildings_1", "attribute_axis": "other"}
    asked = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}
    loop = engine(
        [map_object("buildings_1", (10, 20)), map_object("buildings_2", (40, 60))],
        reasoners=[reasoner_record(
            0, target_noun="building", observations=[asked], questions=[leaf],
            bindings=[{"name": "building", "status": "resolved",
                       "candidates": [{"feature_id": "buildings_1", "reason": "the red roof"}]}])],
        instruction="the building with the red roof",
    )
    serve = engine.serve
    serve.question, serve.commit_fid = "is the roof red?", "buildings_1"
    serve.script["judge"] = _second_pass_then_commit(serve)
    tour = FeatureTour(viewpoints=[TourViewpoint(fid="stop_000", xy=(41.0, 21.0), observations=(asked,))])

    grade_stop(loop, tour.viewpoints[0], workdir=engine.workdir, step_idx=0)
    decision = loop.judge_tour_end(workdir=engine.workdir, operator_intel="the building with the red roof")
    assert decision["terminal"] == "request_second_pass"
    # Only what the graph places is kept, so only that is flown and read.
    assert [vp["target_fid"] for vp in decision["viewpoints_to_revisit"]] == ["buildings_2"]
    apply_judge_extension(search_loop=loop, feature_tour=tour,
                          viewpoints=decision["viewpoints_to_revisit"],
                          bounds_tuple=(0.0, 0.0, 200.0, 200.0), cell_size_m=2.0)
    assert len(tour.viewpoints) == 2
    grade_stop(loop, tour.viewpoints[1], workdir=engine.workdir, step_idx=1)

    first, second = serve.user_texts("stop_round")
    assert "Judge extension request" not in first
    assert "Judge extension request (round 1;" in second
    assert f"reason: {REASON}" in second and "target_fid=buildings_2" in second
    assert "rationale: is its roof red?" in second and "buildings_9" not in second

    committed = loop.judge_tour_end(workdir=engine.workdir, operator_intel="the building with the red roof")
    assert committed["terminal"] == "submit_final_target"
    _, judged_again = serve.user_texts("judge")
    assert "Extensions used: 1/2. 1 request_second_pass remains. Use it only when" in judged_again

    # The commit closed the request: a stop flown after it reads none.
    grade_stop(loop, TourViewpoint(fid="stop_002", xy=(41.0, 21.0), observations=(asked,)), workdir=engine.workdir, step_idx=2)
    assert "Judge extension request" not in serve.user_texts("stop_round")[-1]
