"""Voxel-set helpers for the 3D track matcher.

SAM detections are voxelized on a 0.5 m lattice
(``worlds.perception.geolocate.voxelize_world_cloud``); the runtime matcher
(``worlds.sws.graph.runtime_match._find_track_3d``) compares voxel sets by
coverage through the keys below.
"""

from __future__ import annotations

import numpy as np


VOXEL_LENGTH_M = 0.5
"""Canonical voxel edge length. SAM detection voxels and a runtime node's
``voxels`` share this lattice."""


def voxels_to_keys(voxels: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3) int32`` voxels into ``(N,) int64`` keys for
    ``np.intersect1d``: 21 bits per axis, biased by ``2**20`` so negative
    indices (outside the tile, below ground) do not collide."""
    bias = 1 << 20
    v = voxels.astype(np.int64, copy=False) + bias
    # Outliers beyond 21 bits are masked so they cannot spill into a neighbour field.
    mask = (1 << 21) - 1
    return ((v[:, 0] & mask) << 42) | ((v[:, 1] & mask) << 21) | (v[:, 2] & mask)
