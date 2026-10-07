"""Voxel-set helpers for the 3D track matcher.

SAM detections are voxelized on a 0.5 m lattice
(``worlds.perception.geolocate.voxelize_world_cloud``); the runtime matcher
(``worlds.sws.graph.runtime_match._find_track_3d``) compares voxel sets by
coverage and z range with the helpers below.
"""

from __future__ import annotations

import numpy as np


VOXEL_LENGTH_M = 0.5
"""Canonical voxel edge length. SAM detection voxels and a runtime node's
``voxels`` share this lattice."""


def voxel_z_range(voxels: np.ndarray) -> tuple[float, float]:
    """Return (z_min_m, z_max_m) spanned by a voxel set's z column (column 0);
    ``(inf, -inf)`` when empty."""
    if voxels.shape[0] == 0:
        return float("inf"), float("-inf")
    z_lo = float(voxels[:, 0].min()) * VOXEL_LENGTH_M
    z_hi = (float(voxels[:, 0].max()) + 1.0) * VOXEL_LENGTH_M
    return z_lo, z_hi


def voxels_to_keys(voxels: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3) int32`` voxels into ``(N,) int64`` keys for
    ``np.intersect1d``: 21 bits per axis, biased by ``2**20`` so negative
    indices (outside the tile, below ground) do not collide."""
    bias = 1 << 20
    v = voxels.astype(np.int64, copy=False) + bias
    # Outliers beyond 21 bits are masked so they cannot spill into a neighbour field.
    mask = (1 << 21) - 1
    return ((v[:, 0] & mask) << 42) | ((v[:, 1] & mask) << 21) | (v[:, 2] & mask)


def z_ranges_compatible(
    sam_range: tuple[float, float],
    candidate_range: tuple[float, float],
    *,
    gap_max_m: float,
) -> bool:
    """True when the two z ranges overlap or are within ``gap_max_m``, or
    either is empty. The gap tolerates a detection that saw part of an
    object's height."""
    sam_lo, sam_hi = sam_range
    cand_lo, cand_hi = candidate_range
    if not (np.isfinite(sam_lo) and np.isfinite(sam_hi)):
        return True
    if not (np.isfinite(cand_lo) and np.isfinite(cand_hi)):
        return True
    if sam_hi < cand_lo:
        return (cand_lo - sam_hi) <= gap_max_m
    if cand_hi < sam_lo:
        return (sam_lo - cand_hi) <= gap_max_m
    return True
