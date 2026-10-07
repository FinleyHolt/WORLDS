"""A tracked node's 3D extent is the union of the voxels its frames saw.

Every frame that re-observes a track adds the voxels it saw to the node's
``voxels``; a voxel seen once stays, and nothing is weighted or decays.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_tracked_detected_batch

H = W = 30


def _sighting(voxels: list[list[int]]) -> dict:
    base = MapObject(
        id="pending", class_name="pois", name="car", tags={}, centroid=(0, 0), bbox=(0, 0, 0, 0),
        cell_count=1, orientation=None, provenance="detected",
    )
    mask = np.zeros((H, W), dtype=bool)
    mask[5:7, 5:7] = True
    vox = np.asarray(voxels, dtype=np.int32)
    return {"track_id": "wt_0", "base_node": base, "cells": np.argwhere(mask), "confidence": 0.3,
            "voxel_set": vox, "voxel_z_range": (0.0, 1.0)}


def test_a_tracked_nodes_voxels_are_the_union_of_its_frames():
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    (fid,) = upsert_tracked_detected_batch(graph, [_sighting([[0, 20, 20], [1, 20, 21]])])
    upsert_tracked_detected_batch(graph, [_sighting([[1, 20, 21], [0, 21, 20]])])
    upsert_tracked_detected_batch(graph, [_sighting([[0, 22, 22]])])
    assert graph.nodes[fid].voxels.tolist() == [[0, 20, 20], [0, 21, 20], [0, 22, 22], [1, 20, 21]]
