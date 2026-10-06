"""A pass of any length grades its first stop on that stop's own frame.

A pass perceives every stop before it grades any, so each stop's frame,
corners and masks must outlive the perception of every later stop in the
pass; they are released once the stop is finalized. Here ten stops are
perceived before stop 0 is graded. Vacuity floor: stop 0's view is drawn
after all ten perceptions, and its record is gone once it is finalized.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache, build_object_graph

GRID = (50, 50)
CORNERS = ((0.0, 100.0), (100.0, 100.0), (100.0, 0.0), (0.0, 0.0))


def test_the_first_of_ten_stops_keeps_its_view_until_finalized():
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
    for step in range(10):
        loop.update_perception(
            step_idx=step, pose_xy=(50.0, 50.0), altitude_m=100.0, heading_deg=0.0,
            instruction="the full lot", detections=[],
            bounds_xy_min=(0.0, 0.0), cell_size_m=2.0, grid_shape=GRID,
            sensor_frames_rgb=[np.full((300, 300, 3), 20 * step + 10, np.uint8)],
            view_corners_by_wedge=[CORNERS],
        )

    with loop._lock:
        views = loop._build_examiner_crops_locked(
            target_fid="parking_0", questions=["is the lot full?"], frame_idx=0,
        )
    assert len(views) == 1

    prep = SimpleNamespace(stop_id="stop_000", step_idx=0, frame_idx=0, pose_xy=(50.0, 50.0),
                           alt_m=100.0, heading_deg=0.0, observations_with_verdicts=[])
    loop.advance_at_stop_finalize(prep_record=prep, alive_h=[], replies_by_rid={},
                                  packets_by_rid={})
    assert 0 not in loop.state.perception_by_step
    assert sorted(loop.state.perception_by_step) == list(range(1, 10))
