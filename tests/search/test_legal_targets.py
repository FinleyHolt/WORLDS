"""Every object the runtime graph places is a legal target.

Pins the seam that decides which fids a Reasoner may rank and the Judge may
commit: the runtime graph, detections included, each placed at its grid
centroid's cell centre. The release closed that universe to the receipt's
binding candidates, and under an OSM-only prior no car was ever in it (0
detected commits in 634 episodes). A fid no graph places is not legal: a
ranking that leads with one is demoted, the Reasoner is told why, and its
next answer stands.

Driven through the loop's public seam: a Reasoner armed from a compile on
disk ranks at a stop against the loopback serve, and the Judge commits.
"""

from __future__ import annotations

import json

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

ASKED = {"target_fid": "parking_0", "question_ids": ["r0::q1"]}
LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is a red car parked in the lot?",
        "referent_fid": "parking_0", "attribute_axis": "other"}
STOP = TourViewpoint(fid="stop_000", xy=(121.0, 221.0), observations=(ASKED,))


def _lot_and_car(engine):
    """A lot the receipt bound and a car detected in it that nothing bound,
    on a block whose origin is (100, 200)."""
    return engine(
        [map_object("parking_0", (10, 10), cls="parking"),
         map_object("detected_7", (4, 9), cls="pois", half=0, provenance="detected",
                    name="red car", confidence=0.9)],
        reasoners=[reasoner_record(
            0, target_noun="car", observations=[ASKED], questions=[LEAF], concepts=["car"],
            bindings=[{"name": "lot", "status": "resolved",
                       "candidates": [{"feature_id": "parking_0", "reason": "the lot"}]}])],
        instruction="the red car in the lot", origin=(100.0, 200.0), grid_shape=(20, 20),
    )


def _evidence(engine) -> dict:
    return json.loads((engine.workdir / "flight" / "turns" / "turn_0000" / "r0" / "evidence.json").read_text())


def test_a_reasoner_may_lead_with_a_detection_its_receipt_never_bound(engine):
    loop = _lot_and_car(engine)
    engine.serve.commit_fid = "detected_7"
    grade_stop(loop, STOP, step_idx=0, workdir=engine.workdir)

    assert _evidence(engine)["leader"]["target_fid"] == "detected_7"
    assert len(engine.serve.bodies("stop_round")) == 1  # accepted as first answered
    assert loop.world_xy_for_node("detected_7") == (100.0 + 9.5 * 2.0, 200.0 + 4.5 * 2.0)


def test_a_fid_no_graph_places_is_demoted_and_the_next_answer_stands(engine):
    loop = _lot_and_car(engine)
    serve = engine.serve
    leaders = iter(["buildings_99", "parking_0"])

    def answer(body: dict) -> dict:
        serve.commit_fid = next(leaders)
        return serve.stop_round(body)

    serve.script["stop_round"] = answer
    grade_stop(loop, STOP, step_idx=0, workdir=engine.workdir)

    assert loop.world_xy_for_node("buildings_99") is None
    assert _evidence(engine)["leader"]["target_fid"] == "parking_0"
    first, repaired = serve.bodies("stop_round")
    told = json.dumps(repaired["messages"][len(first["messages"]):])
    assert "[Repair]" in told and "buildings_99" in told


def test_the_judge_may_commit_a_detection_no_reasoner_ranked(engine):
    """No membership gate stands between the Judge and the graph: a runtime
    detection that grounds is committed as the Judge's own answer even when
    every Reasoner ranked a map feature and no receipt bound it."""
    loop = _lot_and_car(engine)
    serve = engine.serve
    serve.commit_fid = "parking_0"
    grade_stop(loop, STOP, workdir=engine.workdir, step_idx=0)
    serve.script["judge"] = lambda body: {"role": "assistant", "content": json.dumps({
        "terminal": "submit_final_target", "target_fid": "detected_7",
        "rationale": "the red car itself"})}

    decision = loop.judge_tour_end(operator_intel="the red car in the lot", workdir=engine.workdir)

    assert "rank=0 fid=parking_0" in serve.user_texts("judge")[0]
    assert (decision["target_fid"], decision["commit_path"]) == ("detected_7", "judge")
    assert loop.snapshot().confirmed_target_xy == (100.0 + 9.5 * 2.0, 200.0 + 4.5 * 2.0)
