"""A tracked node's colour is a vote over every view that saw it.

``colour_reading`` renders ``semantic_attributes["color"]`` as each colour's
share averaged over the views that voted. A re-observed track adds its
view's colour read to those votes, the same fold an untracked repeat gets,
so a car first seen in shadow reads as the colour most of its views agree on.
"""

from __future__ import annotations

import numpy as np

from worlds.perception.viz.color import colour_reading
from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_tracked_detected_batch

H = W = 40


def _voxels(mask: np.ndarray) -> np.ndarray:
    """The mask's ground voxels on the 0.5 m lattice (4x the 2 m grid)."""
    rows, cols = np.nonzero(np.kron(mask, np.ones((4, 4), dtype=bool)))
    return np.stack([np.zeros_like(rows), rows, cols], axis=1).astype(np.int32)


def _sighting(track_id: str, colour: str) -> dict:
    base = MapObject(
        id="pending", class_name="pois", name="car", tags={"label": "car"},
        centroid=(0, 0), bbox=(0, 0, 0, 0), cell_count=1, orientation=None,
        provenance="detected", semantic_attributes={"color": {colour: 1}},
    )
    mask = np.zeros((H, W), dtype=bool)
    mask[10:12, 10:12] = True
    return {"track_id": track_id, "base_node": base, "cells": np.argwhere(mask), "confidence": 0.9,
            "voxel_set": _voxels(mask), "voxel_z_range": (0.0, 0.5)}


def test_a_re_observed_track_adds_its_views_colour_vote():
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    (fid,) = upsert_tracked_detected_batch(graph, [_sighting("wt_0", "black 1.00")])
    upsert_tracked_detected_batch(graph, [_sighting("wt_0", "red 0.80 / orange 0.20")])
    upsert_tracked_detected_batch(graph, [_sighting("wt_0", "red 0.80 / orange 0.20")])
    votes = graph.nodes[fid].semantic_attributes["color"]
    assert votes == {"black 1.00": 1, "red 0.80 / orange 0.20": 2}
    assert colour_reading(votes) == "red 53%, black 33% over 3 views"
