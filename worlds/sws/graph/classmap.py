"""Per-class 0.5 m heightfield + prebake voxelizer.

The 3D voxel matcher needs the true z extent of every CityRefer prebake
object. The shipped ``altitude_m`` / ``height_m`` on each MapObject are
systematically wrong because they describe only the *labelled* chunk of an
object (CityRefer under-covers roofs and ground), so we rebuild them from
the raw SensatUrban PLY: bin each classified point by 2 m and 0.5 m grid
cell, accumulate ``z_min`` / ``z_max`` per cell, both absolute (any class)
and class-filtered. The artefact caches at
``<tile_stem>_classmap.npz`` and is loaded lazily on first access.


``_USE_ABSOLUTE_ZMAX`` controls which classes use absolute vs class-filtered
z_max: tall classes (building / wall / vegetation) span the full envelope
from their own labelled points, so absolute is safe and captures roofs the
class labels missed. Short classes (car / parking / road / street_furniture)
share cells with overhanging tall geometry, so we clamp to their own class
z_max to avoid inflating a car up into a tree.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

log = logging.getLogger(__name__)


# SensatUrban semantic class id -> features.json class name.
# Source: raw PLY has a uint8 ``class`` per point; ids match the
# SensatUrban paper. Spec: benchmark/visualize/prebake_overlay.py
_SENSATURBAN_CLASS_TO_NAME = {
    1: "vegetation",
    2: "building",
    3: "wall",
    5: "parking",
    7: "road",
    8: "street_furniture",
    9: "car",
}


# Classes whose own labelled points span the full vertical extent. For
# everything else, the bake clamps z_max to the class-filtered slice so a
# short object under a tall canopy doesn't inflate.
_USE_ABSOLUTE_ZMAX = frozenset({"building", "wall", "vegetation"})


_FINE_CELL_M = 0.5


VOXEL_LENGTH_M = 0.5
"""Canonical voxel edge length. Matches the classmap fine grid so SAM
detection voxels and prebake voxels share the same lattice."""


def _bounds_from_meta(tile_stem: str | Path) -> dict:
    """Load grid_shape / cell_size_m / x_min / y_min from <tile_stem>_meta.json."""
    meta_path = Path(f"{tile_stem}_meta.json")
    meta = json.loads(meta_path.read_text())
    b = meta["bounds"]
    return {
        "x_min": float(b["x_min"]),
        "y_min": float(b["y_min"]),
        "cell_size_m": float(meta["cell_size_m"]),
        "grid_shape": (int(meta["grid_shape"][0]), int(meta["grid_shape"][1])),
    }


def _build_classmap_from_ply(
    tile_stem: str | Path,
    raw_ply_path: str | Path,
    bounds: dict,
) -> dict:
    """Rebuild the classmap from the raw SensatUrban PLY and cache it.

    Output keys (all float32):
      - ``any_zmin`` / ``any_zmax``                    (H, W)
      - ``any_zmin_fine`` / ``any_zmax_fine``          (4H, 4W)
      - ``<class>_zmin`` / ``<class>_zmax``            (H, W)
      - ``<class>_zmin_fine`` / ``<class>_zmax_fine``  (4H, 4W)
      - ``fine_scale``                                  int32, = 4

    Spec: benchmark/visualize/prebake_overlay.py::_build_class_heightmap.
    """
    import plyfile  # type: ignore[import-untyped]

    log.info("classmap: baking from %s", raw_ply_path)
    ply = plyfile.PlyData.read(str(raw_ply_path))
    v = ply["vertex"]
    xyz = np.stack(
        [
            np.asarray(v["x"], dtype=np.float32),
            np.asarray(v["y"], dtype=np.float32),
            np.asarray(v["z"], dtype=np.float32),
        ],
        axis=-1,
    )
    cls = np.asarray(v["class"], dtype=np.int32)

    H, W = bounds["grid_shape"]
    cs = bounds["cell_size_m"]
    scale = int(round(cs / _FINE_CELL_M))
    Hf, Wf = H * scale, W * scale

    cols_c = ((xyz[:, 0] - bounds["x_min"]) / cs).astype(np.int32)
    rows_c = ((xyz[:, 1] - bounds["y_min"]) / cs).astype(np.int32)
    cols_f = ((xyz[:, 0] - bounds["x_min"]) / _FINE_CELL_M).astype(np.int32)
    rows_f = ((xyz[:, 1] - bounds["y_min"]) / _FINE_CELL_M).astype(np.int32)
    in_bounds = (
        (cols_c >= 0) & (cols_c < W) & (rows_c >= 0) & (rows_c < H)
        & (cols_f >= 0) & (cols_f < Wf) & (rows_f >= 0) & (rows_f < Hf)
    )
    cols_c = cols_c[in_bounds]
    rows_c = rows_c[in_bounds]
    cols_f = cols_f[in_bounds]
    rows_f = rows_f[in_bounds]
    z = xyz[in_bounds, 2]
    cls = cls[in_bounds]

    flat_c = rows_c * W + cols_c
    flat_f = rows_f * Wf + cols_f
    out: dict = {"fine_scale": np.int32(scale)}

    def _accumulate(flat, z_vals, shape, key_min, key_max, store):
        n = shape[0] * shape[1]
        zmin = np.full(n, np.inf, dtype=np.float32)
        zmax = np.full(n, -np.inf, dtype=np.float32)
        np.minimum.at(zmin, flat, z_vals)
        np.maximum.at(zmax, flat, z_vals)
        store[key_min] = zmin.reshape(shape)
        store[key_max] = zmax.reshape(shape)

    _accumulate(flat_c, z, (H, W), "any_zmin", "any_zmax", out)
    _accumulate(flat_f, z, (Hf, Wf), "any_zmin_fine", "any_zmax_fine", out)
    for class_id, class_name in _SENSATURBAN_CLASS_TO_NAME.items():
        m = cls == class_id
        if not np.any(m):
            continue
        _accumulate(flat_c[m], z[m], (H, W), f"{class_name}_zmin", f"{class_name}_zmax", out)
        _accumulate(
            flat_f[m], z[m], (Hf, Wf),
            f"{class_name}_zmin_fine", f"{class_name}_zmax_fine", out,
        )

    cache = Path(f"{tile_stem}_classmap.npz")
    np.savez_compressed(cache, **out)
    log.info("classmap: wrote %s", cache)
    return out


def load_classmap(
    tile_stem: str | Path,
    raw_ply_path: str | Path | None = None,
    *,
    force: bool = False,
) -> dict:
    """Lazy-load (or bake) the per-class heightmap for a tile.

    Reads ``<tile_stem>_classmap.npz`` from disk; rebuilds from the PLY
    when the cache is missing or ``force=True``. Returns a dict of named
    ``ndarray``s keyed as documented in :func:`_build_classmap_from_ply`.

    The runtime hot path passes only ``tile_stem`` once the cache is
    present (typical case after the first episode on a map). The
    CityNav-side bootstrap that first touches a map provides
    ``raw_ply_path`` so the bake can run; subsequent loads hit the cache.
    """
    cache = Path(f"{tile_stem}_classmap.npz")
    if cache.exists() and not force:
        d = dict(np.load(cache, allow_pickle=True))
        if "fine_scale" in d and "any_zmin_fine" in d:
            return d
        log.info("classmap cache at %s lacks fine-grid keys; rebuilding", cache)
    if raw_ply_path is None or not Path(raw_ply_path).exists():
        raise FileNotFoundError(
            f"Classmap cache missing at {cache} and no raw_ply_path provided. "
            "Call load_classmap(tile_stem, raw_ply_path=...) on the first "
            "episode that touches this tile so the bake can run."
        )
    bounds = _bounds_from_meta(tile_stem)
    return _build_classmap_from_ply(tile_stem, raw_ply_path, bounds)


@lru_cache(maxsize=8)
def load_classmap_cached(tile_stem: str) -> dict:
    """Process-local cache around the disk load. Keyed on the stem string
    so a long-running episode hits the same dict every frame instead of
    re-decoding the npz."""
    return load_classmap(tile_stem)


def voxelize_prebake(
    class_name: str,
    footprint_cells_2m: Iterable[Iterable[int]],
    classmap: dict,
    *,
    voxel_length_m: float = VOXEL_LENGTH_M,
) -> np.ndarray:
    """Materialize a CityRefer prebake object's voxel set.

    For each 2 m footprint cell, expand into a 4 x 4 block of 0.5 m
    sub-cells. For each sub-cell with finite ``z_min`` / ``z_max``,
    materialize a voxel column from ``floor(z_min / voxel_length_m)`` up
    to (not including) ``ceil(z_max / voxel_length_m)``. ``z_max`` follows
    the :data:`_USE_ABSOLUTE_ZMAX` rule.

    Returns ``(N, 3)`` int32 with rows ``(z_idx, row_fine, col_fine)``.
    ``row_fine`` / ``col_fine`` are indices on the 0.5 m sub-grid, so they
    share a lattice with SAM detection voxels produced at the same
    voxel length.

    Returns an empty ``(0, 3)`` array when the object has no cells or no
    finite z range in any sub-cell (e.g. footprint outside the tile).
    """
    cells = np.asarray(list(footprint_cells_2m), dtype=np.int32).reshape(-1, 2)
    if cells.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    z_min_abs = classmap.get("any_zmin_fine")
    if class_name in _USE_ABSOLUTE_ZMAX:
        z_max_src = classmap.get("any_zmax_fine")
    else:
        z_max_src = classmap.get(f"{class_name}_zmax_fine")
    if z_min_abs is None or z_max_src is None:
        return np.empty((0, 3), dtype=np.int32)
    fine_scale = int(classmap.get("fine_scale", 4))
    Hf, Wf = z_min_abs.shape

    base_rows = cells[:, 0] * fine_scale
    base_cols = cells[:, 1] * fine_scale
    sub_offsets = np.arange(fine_scale, dtype=np.int32)
    dr, dc = np.meshgrid(sub_offsets, sub_offsets, indexing="ij")
    dr = dr.reshape(-1)
    dc = dc.reshape(-1)
    sub_rows = (base_rows[:, None] + dr[None, :]).reshape(-1)
    sub_cols = (base_cols[:, None] + dc[None, :]).reshape(-1)
    inb = (sub_rows >= 0) & (sub_rows < Hf) & (sub_cols >= 0) & (sub_cols < Wf)
    sub_rows = sub_rows[inb]
    sub_cols = sub_cols[inb]
    if sub_rows.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    zmin_vals = z_min_abs[sub_rows, sub_cols]
    zmax_vals = z_max_src[sub_rows, sub_cols]
    finite = np.isfinite(zmin_vals) & np.isfinite(zmax_vals) & (zmax_vals > zmin_vals)
    if not np.any(finite):
        return np.empty((0, 3), dtype=np.int32)
    sub_rows = sub_rows[finite]
    sub_cols = sub_cols[finite]
    zmin_vals = zmin_vals[finite]
    zmax_vals = zmax_vals[finite]

    z_lo = np.floor(zmin_vals / voxel_length_m).astype(np.int32)
    z_hi = np.ceil(zmax_vals / voxel_length_m).astype(np.int32)
    counts = np.maximum(z_hi - z_lo, 1)
    total = int(counts.sum())
    out = np.empty((total, 3), dtype=np.int32)
    write = 0
    for i in range(sub_rows.size):
        n = int(counts[i])
        if n <= 0:
            continue
        out[write : write + n, 0] = np.arange(z_lo[i], z_lo[i] + n, dtype=np.int32)
        out[write : write + n, 1] = sub_rows[i]
        out[write : write + n, 2] = sub_cols[i]
        write += n
    out = out[:write]
    if out.shape[0] == 0:
        return out
    # Deduplicate (one (z, r, c) per voxel even if multiple sub-cells map there).
    return np.unique(out, axis=0)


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
    # into a neighbouring field — they still hash to nonsense (no match),
    # but they no longer false-collide with a real voxel.
    mask = (1 << 21) - 1
    return ((v[:, 0] & mask) << 42) | ((v[:, 1] & mask) << 21) | (v[:, 2] & mask)


def coverage_metrics(
    sam_voxels: np.ndarray,
    candidate_voxels: np.ndarray,
) -> tuple[int, float, float]:
    """Compute both asymmetric coverage fractions for a SAM vs candidate
    voxel set.

    Returns ``(inter_count, frac_in_pb, frac_of_pb)`` where
    ``frac_in_pb = inter / |sam|`` (what fraction of the SAM detection
    lies inside the candidate) and ``frac_of_pb = inter / |candidate|``
    (what fraction of the candidate is covered by the SAM detection).

    Both fractions matter for matching:

    - ``frac_in_pb`` answers "is this SAM detection mostly *inside* the
      candidate?" — handles partial-side observations where SAM only sees
      a sliver of a much larger prebake.
    - ``frac_of_pb`` answers "does this SAM detection *cover* most of the
      candidate?" — handles wide SAM masks spanning several small
      prebakes (a row of townhomes segmented as one building).
    """
    if sam_voxels.shape[0] == 0 or candidate_voxels.shape[0] == 0:
        return 0, 0.0, 0.0
    sam_keys = voxels_to_keys(sam_voxels)
    cand_keys = voxels_to_keys(candidate_voxels)
    inter = np.intersect1d(sam_keys, cand_keys, assume_unique=False)
    n = int(inter.size)
    return (
        n,
        n / float(sam_voxels.shape[0]),
        n / float(candidate_voxels.shape[0]),
    )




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
