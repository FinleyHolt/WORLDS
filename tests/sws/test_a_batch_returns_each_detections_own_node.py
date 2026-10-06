"""A tracked batch returns, for each detection, the node it landed on.

``upsert_tracked_detected_batch`` answers in input order. A repeat sighting
whose projected mask is empty still re-observes the node it matched, and
the repeats after it keep their own nodes.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_tracked_detected_batch

H = W = 40


def _voxels(mask: np.ndarray) -> np.ndarray:
    """The mask's ground voxels on the 0.5 m lattice (4x the 2 m grid)."""
    rows, cols = np.nonzero(np.kron(mask, np.ones((4, 4), dtype=bool)))
    return np.stack([np.zeros_like(rows), rows, cols], axis=1).astype(np.int32)


def _sighting(track_id: str, r0: int | None) -> dict:
    base = MapObject(
        id="pending", class_name="pois", name="car", tags={}, centroid=(0, 0), bbox=(0, 0, 0, 0),
        cell_count=1, orientation=None, provenance="detected",
    )
    mask = np.zeros((H, W), dtype=bool)
    if r0 is not None:
        mask[r0 : r0 + 2, 5:7] = True
    return {"track_id": track_id, "base_node": base, "grid_mask": mask, "confidence": 0.9,
            "voxel_set": _voxels(mask), "voxel_z_range": (0.0, 0.5)}


def test_a_repeat_with_an_empty_mask_keeps_every_later_repeats_node():
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    first = upsert_tracked_detected_batch(graph, [_sighting("wt_0", 5), _sighting("wt_1", 20)])
    again = upsert_tracked_detected_batch(graph, [_sighting("wt_0", None), _sighting("wt_1", 21)])
    assert again == first
