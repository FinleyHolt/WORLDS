"""The Examiner's anchor context names the object's class and world position.

A graph object carries ``class_name``, ``name`` and a grid centroid; the
context line reads the class, the name when there is one, and the centroid
placed in the world frame, the frame every other position the Examiner
reads is in. Vacuity floor: the candidate is a named prior and the line
carries all three.
"""

from __future__ import annotations

from tests.wire import examined, grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint


def test_the_anchor_context_reads_class_name_and_world_xy(engine):
    asked = {"target_fid": "parking_3", "question_ids": ["r0::q1"]}
    loop = engine([map_object("parking_3", (10, 20), cls="parking", half=1, name="Roble Lot")],
                  origin=(100.0, 200.0), grid_shape=(50, 50),
                  reasoners=[reasoner_record(0, target_noun="lot", observations=[asked], questions=[
                      {"id": "r0::q1", "kind": "leaf", "text": "is it full?", "referent_fid": "parking_3"}])])
    engine.serve.commit_fid = "parking_3"
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(141.0, 221.0), observations=(asked,)), workdir=engine.workdir, step_idx=0)
    text, _views = examined(engine.serve.bodies("examine")[0])
    assert "ANCHOR CONTEXT:\nclass=parking, name='Roble Lot', world_xy=(141.0, 221.0)" in text
