"""A detection merges only into a runtime node of its own class.

Paper §III-B: repeated detections of the same object are "matched by class
and position". Every matcher in ``worlds.sws.graph.runtime_match`` gates on
the graph category a detection carries (``class_name``, the category
``resolve_class_hint`` files its label under): a car parked on a lot stays
its own node beside the lot's, and a car seen again under a new track id
folds into the node it already has.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_tracked_detected_batch

H = W = 60


def _graph() -> ObjectGraph:
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    return graph


def _base(class_name: str, label: str) -> MapObject:
    return MapObject(
        id="pending", class_name=class_name, name=label, tags={"label": label},
        centroid=(0, 0), bbox=(0, 0, 0, 0), cell_count=1, orientation=None,
        provenance="detected",
    )


def _square(r0: int, c0: int, side: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=bool)
    mask[r0 : r0 + side, c0 : c0 + side] = True
    return mask


def _voxels(r0: int, c0: int, side: int) -> np.ndarray:
    """The square's ground voxels on the 0.5 m lattice (4x the 2 m grid)."""
    rr, cc = np.meshgrid(
        np.arange(r0 * 4, (r0 + side) * 4), np.arange(c0 * 4, (c0 + side) * 4), indexing="ij"
    )
    return np.stack([np.zeros(rr.size), rr.ravel(), cc.ravel()], axis=1).astype(np.int32)


def _replace(track_id: str, class_name: str, label: str, r0: int, c0: int, side: int) -> dict:
    return {
        "track_id": track_id,
        "base_node": _base(class_name, label),
        "cells": np.argwhere(_square(r0, c0, side)),
        "confidence": 0.9,
        "voxel_set": _voxels(r0, c0, side),
        "voxel_z_range": (0.0, 0.5),
    }


def test_a_car_on_a_lot_stays_two_nodes_in_one_frame():
    graph = _graph()
    car = _replace("wt_0", "pois", "car", 10, 10, 2)
    lot = _replace("wt_1", "parking", "parking lot", 5, 5, 15)
    ids = upsert_tracked_detected_batch(graph, [car, lot])
    assert len(set(ids)) == 2
    assert {graph.nodes[i].class_name for i in ids} == {"pois", "parking"}
    assert graph.nodes[ids[0]].cell_count == 4


def test_a_car_on_a_lot_stays_two_nodes_across_stops():
    graph = _graph()
    (lot_id,) = upsert_tracked_detected_batch(graph, [_replace("wt_1", "parking", "parking lot", 5, 5, 15)])
    (car_id,) = upsert_tracked_detected_batch(graph, [_replace("wt_0", "pois", "car", 10, 10, 2)])
    assert car_id != lot_id
    assert graph.nodes[lot_id].cell_count == 225 and graph.nodes[car_id].cell_count == 4


def test_a_car_seen_again_under_a_new_track_id_stays_one_node():
    graph = _graph()
    (first,) = upsert_tracked_detected_batch(graph, [_replace("wt_0", "pois", "car", 10, 10, 2)])
    (again,) = upsert_tracked_detected_batch(graph, [_replace("wt_7", "pois", "red car", 10, 10, 2)])
    assert again == first
    assert len(graph.nodes) == 1 and graph.nodes[first].observation_count == 2
