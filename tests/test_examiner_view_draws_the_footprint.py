"""Every candidate is graded on a view with its own map footprint drawn.

The paper's Examiner reads "up to two views in which the object's map
footprint and the detected masks are drawn". A stop whose frame holds no
segmented object on or beside a map candidate still draws that candidate's
footprint, so the Examiner grades the pixels under it rather than falling
back to text. Vacuity floor: the stop has no mask at all, and the one view
leads with the candidate's footprint mark.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.search_loop import StopPerception
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache, build_object_graph

GRID = (50, 50)


def test_a_stop_with_no_mask_still_draws_the_candidates_footprint():
    features = {"parking": [{"cells": [[r, c] for r in range(10, 30) for c in range(10, 30)],
                             "amenity": "parking"}]}
    graph = build_object_graph(features, cell_size_m=2.0, grid_shape=GRID)
    attach_mask_cache(graph, GRID, features=features)
    world = WorldState(grid_domain=GridDomain(height=GRID[0], width=GRID[1], cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features=features, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    corners = ((0.0, 100.0), (100.0, 100.0), (100.0, 0.0), (0.0, 0.0))
    loop.state.perception_by_step = {
        3: StopPerception(frames=[np.full((300, 300, 3), 90, np.uint8)], corners=[corners], masks={}),
    }

    with loop._lock:
        views = loop._build_examiner_crops_locked(
            target_fid="parking_0", questions=["is the lot full?"], frame_idx=3,
        )

    assert len(views) == 1
    label, jpeg = views[0]
    assert jpeg[:2] == b"\xff\xd8"
    assert "mark 1 = parking_0: the candidate's own map footprint" in label
