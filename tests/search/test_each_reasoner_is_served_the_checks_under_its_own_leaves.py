"""Each Reasoner is served the graph's checks under its own leaves.

At a stop the graph checks every leaf an alive Reasoner's observations ask
against every object those observations name (``examination.sweep_stop``),
and each Reasoner's stop packet shows, under each of its own leaves and
each of its candidates, the check's score, visibility and how it was
scored; another Reasoner's leaf is not in its packet. A question id an
observation names that no leaf holds is passed over, not the end of the
observation. Read off the Reasoners' requests to the loopback serve.
"""

from __future__ import annotations

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

WEST = "Is it west of the depot?"
NORTH = "Is it north of the depot?"


def _leaf(rid: int, text: str) -> dict:
    return {"id": f"r{rid}::q1", "kind": "leaf", "text": text, "referent_fid": "buildings_1",
            "attribute_axis": "spatial_relation"}


def test_each_reasoners_packet_shows_the_checks_under_its_own_leaves(engine):
    # The candidate stands 60 m due west of the depot (30 cells of 2 m).
    loop = engine([map_object("buildings_0", (50, 20)), map_object("buildings_1", (50, 50))],
                  reasoners=[
                      reasoner_record(0, target_noun="building", questions=[_leaf(0, WEST)],
                                      observations=[{"target_fid": "buildings_0",
                                                     "question_ids": ["r0::q7", "r0::q1"]}]),
                      reasoner_record(1, target_noun="building", questions=[_leaf(1, NORTH)],
                                      observations=[{"target_fid": "buildings_0",
                                                     "question_ids": ["r1::q1"]}]),
                  ],
                  instruction="the building west of the depot")
    engine.serve.commit_fid = "buildings_0"
    asked = {"target_fid": "buildings_0", "question_ids": ["r0::q1", "r1::q1"]}
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(40.0, 100.0), observations=(asked,)), workdir=engine.workdir, step_idx=0)

    packets = engine.serve.user_texts("stop_round")
    (mine,) = [p for p in packets if "- r0::q1 " in p]
    (theirs,) = [p for p in packets if "- r1::q1 " in p]
    west = (f"sweep qid=r0::q1 {WEST!r} ref=buildings_1 axis=spatial_relation match=1.00 vis=0.50 :: "
            "relation='west of' expected_bearing=90deg actual=90deg delta=0deg dist=60m outcome=match")
    north = (f"sweep qid=r1::q1 {NORTH!r} ref=buildings_1 axis=spatial_relation match=0.00 vis=0.50 :: "
             "relation='north of' expected_bearing=180deg actual=90deg delta=90deg dist=60m outcome=miss")
    assert west in mine and "- r1::q1 " not in mine
    assert north in theirs and "- r0::q1 " not in theirs
    assert mine.count("sweep qid=") == 1 and theirs.count("sweep qid=") == 1
