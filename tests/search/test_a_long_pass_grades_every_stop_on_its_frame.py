"""A pass of any length grades its first stop on that stop's own frame.

A pass perceives every stop before it grades any, so each stop's frame,
corners and masks must outlive the perception of every later stop in the
pass; they are released once the stop is finalized. Here ten stops are
perceived before stop 0 is graded. Vacuity floor: stop 0's view is drawn
after all ten perceptions, and its record is gone once it is finalized.
"""

from __future__ import annotations

import numpy as np

from tests.wire import examined, grade_stop, perceive_stop, reasoner_record
from worlds.search.feature_tour import TourViewpoint

GRID = (50, 50)
FEATURES = {"parking": [{"cells": [[r, c] for r in range(10, 30) for c in range(10, 30)],
                         "amenity": "parking"}]}
ASKED = {"target_fid": "parking_0", "question_ids": ["r0::q1"]}


def test_the_first_of_ten_stops_keeps_its_view_until_finalized(engine):
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "is the lot full?", "referent_fid": "parking_0"}
    loop = engine(features=FEATURES, grid_shape=GRID,
                  reasoners=[reasoner_record(0, target_noun="lot", questions=[leaf], observations=[ASKED])])
    engine.serve.question, engine.serve.commit_fid = "is the lot full?", "parking_0"
    for step in range(10):
        perceive_stop(loop, step, [], center_xy=(50.0, 50.0), half_m=50.0, tile=engine.tile,
                      frame_px=300, rgb=np.full((300, 300, 3), 20 * step + 10, np.uint8))

    def grade(step: int):
        grade_stop(loop, TourViewpoint(fid=f"stop_{step:03d}", xy=(41.0, 41.0), observations=(ASKED,)),
                   workdir=engine.workdir, step_idx=step)
        return examined(engine.serve.bodies("examine")[-1])[1]

    (first,) = grade(0)
    assert np.median(first) < 40, "stop 0 was graded on a later stop's frame"
    assert grade(0) == []  # finalized: its frame is gone
    (last,) = grade(9)
    assert np.median(last) > 150  # the later stops' frames are still held
