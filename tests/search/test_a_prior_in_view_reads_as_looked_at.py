"""A map object a stop's frame shows reads as looked at.

When a stop's frame is folded (``SearchLoop.update_perception``), every map
object whose footprint the frame shows has its colour read off the pixels
under that footprint, and counts as seen: the graph tools then tag it
``prior_confirmed`` with how many frames have shown it, where an object no
frame has shown stays ``prior``. Read off Find's rows on the tool context a
stop's Reasoners and Examiner query.
"""

from __future__ import annotations

import numpy as np

from tests.wire import map_object, perceive_stop
from worlds.search.llm.tools import get_feature_context, search_features

RED = (200, 30, 30)


def _rows(loop, step: int) -> dict[str, dict]:
    prep = loop.advance_at_stop_prep(stop_id=f"stop_{step:03d}", pose_xy=(100.0, 100.0), alt_m=120.0,
                                     heading_deg=0.0, observations=[], step_idx=step, frame_idx=step)
    return {row["id"]: row for row in search_features(prep.ctx, category="buildings")}


def test_a_map_object_a_frame_shows_is_tagged_seen_and_counted(engine):
    # The frame is the 50 m square around (100, 100); buildings_0 stands in
    # it, buildings_1 at (21, 21) does not.
    loop = engine([map_object("buildings_0", (50, 50), half=4), map_object("buildings_1", (10, 10), half=4)])
    red = np.full((100, 100, 3), RED, np.uint8)

    before = _rows(loop, 0)
    assert [before[f]["provenance_state"] for f in ("buildings_0", "buildings_1")] == ["prior", "prior"]

    perceive_stop(loop, 1, [], center_xy=(100.0, 100.0), half_m=25.0, tile=engine.tile, rgb=red)
    seen = _rows(loop, 1)
    assert (seen["buildings_0"]["provenance_state"], seen["buildings_0"]["observation_count"]) == (
        "prior_confirmed", 1)
    assert seen["buildings_1"]["provenance_state"] == "prior" and "observation_count" not in seen["buildings_1"]
    (reading,) = loop.runtime_graph.nodes["buildings_0"].semantic_attributes["color"]
    assert reading.startswith("red "), reading  # a mixture, largest share first

    perceive_stop(loop, 2, [], center_xy=(100.0, 100.0), half_m=25.0, tile=engine.tile, rgb=red)
    assert _rows(loop, 2)["buildings_0"]["observation_count"] == 2


def test_a_looked_at_map_objects_colour_is_served_and_ranks_find(engine):
    # buildings_1 is the larger, so a colour-only query ranks it first until
    # buildings_0's colour is read; Inspect then serves that reading.
    loop = engine([map_object("buildings_0", (50, 50), half=4), map_object("buildings_1", (10, 10), half=6)])
    red = np.full((100, 100, 3), RED, np.uint8)
    perceive_stop(loop, 1, [], center_xy=(100.0, 100.0), half_m=25.0, tile=engine.tile, rgb=red)
    prep = loop.advance_at_stop_prep(stop_id="stop_002", pose_xy=(100.0, 100.0), alt_m=120.0,
                                     heading_deg=0.0, observations=[], step_idx=2, frame_idx=2)
    rows = search_features(prep.ctx, query="red", category="buildings")
    assert [r["id"] for r in rows] == ["buildings_0", "buildings_1"]
    assert get_feature_context(prep.ctx, "buildings_0")["color"].startswith("red ")
    assert "color" not in get_feature_context(prep.ctx, "buildings_1")
