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


def voxel_z_range(voxels: np.ndarray, *, voxel_length_m: float = VOXEL_LENGTH_M) -> tuple[float, float]:
    """Return (z_min_m, z_max_m) in meters spanned by a voxel set's column.

    Empty input returns ``(float('inf'), float('-inf'))`` so callers can
    cheaply detect "no z evidence yet" without a separate flag.
    """
    if voxels.shape[0] == 0:
        return float("inf"), float("-inf")
    z_lo = float(voxels[:, 0].min()) * voxel_length_m
    z_hi = (float(voxels[:, 0].max()) + 1.0) * voxel_length_m
    return z_lo, z_hi


def voxels_to_keys(voxels: np.ndarray) -> np.ndarray:
    """Pack ``(N, 3) int32`` voxels into ``(N,) int64`` hash keys for set
    intersection via ``np.intersect1d``. Each axis gets 21 bits, enough
    for a 2 M-cell tile and a ~1 km z range at 0.5 m. The bias of
    ``2**20`` per axis tolerates negative voxel indices (drone projecting
    outside the tile bounds, depth-noise samples below the ground plane),
    which would otherwise collide with positive indices in adjacent
    fields under the bit-shift packing.
    """
    bias = 1 << 20
    v = voxels.astype(np.int64, copy=False) + bias
    # Mask to 21 bits per field to keep extreme outliers from spilling
    # into a neighbouring field; they still hash to nonsense (no match),
    # so they cannot false-collide with a real voxel.
    mask = (1 << 21) - 1
    return ((v[:, 0] & mask) << 42) | ((v[:, 1] & mask) << 21) | (v[:, 2] & mask)


def z_ranges_compatible(
    sam_range: tuple[float, float],
    candidate_range: tuple[float, float],
    *,
    gap_max_m: float = 1.0,
) -> bool:
    """True when the two z ranges overlap or are within ``gap_max_m``.

    Used as a sanity gate: a SAM detection at z=22 m cannot match a
    candidate car prebake at z=15-17 m. Tolerates partial-z observations
    (SAM only sees half an object's height from one angle).
    """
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
