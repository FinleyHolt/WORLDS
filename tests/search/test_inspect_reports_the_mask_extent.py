"""Inspect reports a node's long x short mask extent, ``cells_extent_m``.

The prompts promise the field. A bare ``except Exception: pass`` around it
hid the extent's ``ndarray.ptp`` call, which NumPy 2 removed, so the field
never reached the model. Vacuity floor: the node's mask spans 11 x 5 cells
of 2 m.
"""

from __future__ import annotations

import json

from worlds.search.llm.tools import ToolContext, dispatch_tool
from worlds.sws.graph.mask_cache import attach_mask_cache
from worlds.sws.graph.model import MapObject, ObjectGraph


def test_inspect_carries_the_extent_of_the_cached_mask():
    node = MapObject(
        id="buildings_0", class_name="buildings", name="Long Shed", tags={"building": "yes"},
        centroid=(12, 15), bbox=(10, 10, 14, 20), cell_count=55, orientation=90.0,
    )
    graph = ObjectGraph(nodes={"buildings_0": node}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (50, 50))
    ctx = ToolContext(grid_shape=(50, 50), features={}, graph=graph, cell_size_m=2.0, tile_name="t::mask-extent")
    answer = json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": "buildings_0"}))
    assert answer["cells_extent_m"] == [22.0, 10.0]
