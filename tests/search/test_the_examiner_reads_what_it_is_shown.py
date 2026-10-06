"""The Examiner reads each predicate once, a caption, and the marks it is shown.

Three Reasoners asking the same question put it in REQUIRED PREDICATES
three times (and in the verdict commit, and in the Judge's verdict block).
The crop caption was a debug string (``candidate=… wedge=0 q='…'``). The
text-only call, which has no view, was told of "the marked views" and "a
marked detection's fid from the legend". The verdict commit packet left
``satisfying_fid`` out of the fields it listed and said "finished
querying". The view prompt called mark 1 "the candidate's own mask", while
mark 1 is the candidate's own footprint. And a detection candidate the stop
did not segment again got no mark of its own (its footprint was said to be
"already in the frame"); it now leads its view with its mask footprint from
an earlier stop.

Everything here is read off the Examiner's requests to the loopback serve,
the stops' frames folded through the loop's own perception step.
"""

from __future__ import annotations

import json

import numpy as np

from tests.wire import examined, grade_stop, map_object, perceive_stop, reasoner_record, response_schema
from worlds.search.feature_tour import TourViewpoint

QUESTION = "Is a red car beside it?"


def _reasoner(rid: int) -> dict:
    leaf = {"id": f"r{rid}::q1", "kind": "leaf", "text": QUESTION, "referent_fid": "parking_0"}
    return reasoner_record(rid, target_noun="car", concepts=["car"], questions=[leaf],
                           observations=[{"target_fid": "parking_0", "question_ids": [f"r{rid}::q1"]}])


def _lot(engine, n_reasoners: int = 1):
    loop = engine([map_object("parking_0", (50, 50), cls="parking", half=8)],
                  reasoners=[_reasoner(rid) for rid in range(n_reasoners)], instruction="the red car")
    engine.serve.question, engine.serve.commit_fid = QUESTION, "parking_0"
    return loop


def _grade(loop, step: int, target: str, n_reasoners: int = 1) -> None:
    asked = {"target_fid": target, "question_ids": [f"r{rid}::q1" for rid in range(n_reasoners)]}
    grade_stop(loop, TourViewpoint(fid=f"stop_{step:03d}", xy=(101.0, 101.0), observations=(asked,)),
               step_idx=step)


def _perceive(engine, loop, step: int, masks) -> None:
    perceive_stop(loop, step, masks, center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile)


def test_a_question_three_reasoners_asked_is_one_predicate(engine):
    loop = _lot(engine, n_reasoners=3)
    _grade(loop, 0, "parking_0", n_reasoners=3)
    (body,) = engine.serve.bodies("examine")
    text, _views = examined(body)
    predicates = text.split("REQUIRED PREDICATES:", 1)[1].split("\n\n", 1)[0]
    assert predicates.count(QUESTION) == 1
    (verdict,) = engine.serve.bodies("verdict")
    assert verdict["messages"][-1]["content"].count(QUESTION) == 1


def test_the_caption_names_the_candidate_and_the_badges(engine):
    loop = _lot(engine)
    _perceive(engine, loop, 3, [])
    _grade(loop, 3, "parking_0")
    text, (_view,) = examined(engine.serve.bodies("examine")[0])
    (caption,) = [line for line in text.splitlines() if line.strip().startswith("- crop 1:")]
    assert caption.strip().startswith("- crop 1: marked view of candidate parking_0; each numbered badge")
    assert "wedge=" not in caption and "q=" not in caption


def test_a_detection_the_stop_did_not_segment_leads_with_its_own_footprint(engine):
    loop = _lot(engine)
    car = np.zeros((100, 100), dtype=bool)
    car[46:52, 48:54] = True
    _perceive(engine, loop, 0, [("car", car, 0.9)])
    (car_fid,) = [f for f, n in loop.runtime_graph.nodes.items() if n.provenance == "detected"]
    _perceive(engine, loop, 3, [])
    _grade(loop, 3, car_fid)
    text, (view,) = examined(engine.serve.bodies("examine")[0])
    assert view.ndim == 3
    assert f"mark 1 = {car_fid}: the candidate's mask footprint from an earlier stop (car)" in text


def test_the_text_path_is_not_told_of_views_it_does_not_have(engine):
    loop = _lot(engine)
    _grade(loop, 0, "parking_0")  # no frame was kept for this stop: no view
    text, views = examined(engine.serve.bodies("examine")[0])
    assert views == [] and "CROPS" not in text
    schema = json.dumps(response_schema(engine.serve.bodies("verdict")[0]))
    assert "the marked views when shown" in schema
    assert "a marked detection's fid from the legend" not in schema
    assert "from the legend when shown, or a runtime row from search_features" in schema


def test_the_verdict_commit_lists_every_field_the_schema_requires(engine):
    loop = _lot(engine)
    _grade(loop, 0, "parking_0")
    (verdict,) = engine.serve.bodies("verdict")
    packet = " ".join(verdict["messages"][-1]["content"].split())
    assert packet.startswith("You have finished grading.")
    for field in response_schema(verdict)["required"]:
        assert f"``{field}``" in packet, field
    assert "``satisfying_fid`` (a fid, or null)" in packet


def test_the_view_prompt_names_mark_one_as_the_candidates_footprint(engine):
    loop = _lot(engine)
    _perceive(engine, loop, 0, [])
    _grade(loop, 0, "parking_0")
    (body,) = engine.serve.bodies("examine")
    prompt = " ".join(next(m["content"] for m in body["messages"] if m["role"] == "system").split())
    assert "own mask when it has one" not in prompt
    assert "mark 1 is the candidate's own footprint" in prompt
