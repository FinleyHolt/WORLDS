"""Every candidate is graded on a view with its own map footprint drawn.

The Examiner reads one view in which the object's map footprint and the
detected masks are drawn. A stop whose frame holds no
segmented object on or beside a map candidate still draws that candidate's
footprint, so the Examiner grades the pixels under it rather than falling
back to text. Vacuity floor: the stop has no mask at all, and the one view
leads with the candidate's footprint mark.
"""

from __future__ import annotations

from tests.wire import examined, grade_stop, perceive_stop, reasoner_record
from worlds.search.feature_tour import TourViewpoint

GRID = (50, 50)
FEATURES = {"parking": [{"cells": [[r, c] for r in range(10, 30) for c in range(10, 30)],
                         "amenity": "parking"}]}


def test_a_stop_with_no_mask_still_draws_the_candidates_footprint(engine):
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "is the lot full?", "referent_fid": "parking_0"}
    asked = {"target_fid": "parking_0", "question_ids": ["r0::q1"]}
    loop = engine(features=FEATURES, grid_shape=GRID,
                  reasoners=[reasoner_record(0, target_noun="lot", questions=[leaf], observations=[asked])])
    engine.serve.question, engine.serve.commit_fid = "is the lot full?", "parking_0"
    perceive_stop(loop, 3, [], center_xy=(50.0, 50.0), half_m=50.0, tile=engine.tile, frame_px=300)
    grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 41.0), observations=(asked,)), workdir=engine.workdir, step_idx=3)

    text, views = examined(engine.serve.bodies("examine")[0])
    assert len(views) == 1 and views[0].ndim == 3
    assert "mark 1 = parking_0: the candidate's own map footprint" in text
