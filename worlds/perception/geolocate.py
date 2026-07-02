"""Pixel -> world (x, y) projection for the citynav_native runtime.

The vendored upstream crop is orthographic, so pixel -> world inverts
the yaw-rotated view-square affine over
``Observation.ortho_view_corners_xy``:

- ``project_mask_to_world_ortho`` returns world geometry (centroid,
  bbox, optional xy/xyz clouds) for a detection. Used by the SAM 3.1
  video adapter to stamp world geometry onto a ``DetectedObject``. A
  detection whose mask has fewer than ``min_valid_depth_pixels`` valid
  samples is dropped entirely rather than have its world coordinates
  synthesised from a flat-ground fallback.
- ``project_mask_to_tile_cells_ortho`` rasterises the same projected
  pixel cloud onto a tile grid, returning a ``TileProjectedMask`` for
  the per-step belief upsert.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class TileProjectedMask:
    """Mask rasterised onto the tile grid."""

    grid_mask: np.ndarray  # (tile_H, tile_W) bool
    cells: list[list[int]]  # list of [row, col] for non-zero cells
    centroid_rc: tuple[int, int]
    cell_count: int
    centroid_xy: tuple[float, float]


@dataclass
class ProjectedMask:
    """Per-mask projection result.

    ``world_xy`` is the mean (east, north) of the projected mask pixels.
    ``tile_cells`` is the projected mask rasterised onto the tile grid as
    an ``(N, 2) int32`` array of (row, col) positions; populated when the
    caller passes a ``tile`` (TileFrame) and ``None`` otherwise. The
    downstream mask-IoU re-identification reads ``tile_cells``; AABB
    envelopes are no longer carried because thin diagonal features have
    AABBs that swallow unrelated detections.
    """

    world_xy: tuple[float, float]
    n_valid_pixels: int
    # Per-valid-mask-pixel world (x, y) — shape ``(n_valid_pixels, 2)``,
    # float32. Used by callers that need to re-project the mask through
    # a different 2D frame (e.g. the satellite ortho) for visualization
    # at pixel fidelity. None means the caller asked the adapter to
    # skip computing it (default in the runtime hot path, where the
    # centroid + tile_cells are all the re-id matcher needs).
    world_xy_cloud: np.ndarray | None = None
    # Per-valid-mask-pixel world (x, y, z) — shape ``(n_valid_pixels, 3)``,
    # float32. The 3D voxel matcher consumes this directly: it floor-divides
    # by the voxel length and unique-rounds to a sparse voxel set. None
    # when the caller did not request 3D output.
    world_xyz_cloud: np.ndarray | None = None
    # Tile-grid (row, col) cells the mask rasterises into, ``(N, 2)
    # int32``. Populated only when ``project_mask_to_world`` received a
    # ``tile``; ``None`` otherwise (no-tile harnesses don't need it).
    tile_cells: np.ndarray | None = None


@dataclass
class TileFrame:
    """Minimal tile georef needed to rasterise a projected mask."""

    x_min: float
    y_min: float
    cell_size_m: float
    grid_shape: tuple[int, int]  # (H, W)


def world_xy_to_grid_rc(x: float, y: float, frame: TileFrame) -> tuple[int, int]:
    """World (x, y) to tile (row, col). Row 0 = south edge (= y_min),
    col 0 = west edge (= x_min). Matches the bake's grid convention,
    verified end-to-end against CityRefer object positions.
    """
    col = int(round((x - frame.x_min) / frame.cell_size_m - 0.5))
    row = int(round((y - frame.y_min) / frame.cell_size_m - 0.5))
    return row, col


# ---------------------------------------------------------------------------
# Depth-aware projection (the runtime ingest path)
# ---------------------------------------------------------------------------


def _default_min_valid_depth_pixels() -> int:
    """Env-tunable threshold (default 16). Read once per call so it
    follows ``PERCEPTION_MIN_VALID_DEPTH_PIXELS`` set in the env."""
    return int(os.environ.get("PERCEPTION_MIN_VALID_DEPTH_PIXELS", "16"))


def voxelize_world_cloud(
    world_xyz_cloud: np.ndarray,
    tile: TileFrame,
    *,
    voxel_length_m: float = 0.5,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Voxelize a per-pixel world ``(x, y, z)`` cloud onto the tile's
    fine grid.

    Returns ``(voxels, (z_min_m, z_max_m))`` where ``voxels`` is
    ``(N, 3) int32`` rows of ``(z_idx, row, col)`` on a tile-aligned
    lattice with cell edge ``voxel_length_m`` (default 0.5 m, matching
    the classmap fine grid). The world z is mapped via
    ``floor(z / voxel_length_m)`` so z_idx 0 == world z ∈ [0, 0.5);
    tile-grid row/col share the lattice with
    :func:`world_state.graph.classmap.voxelize_prebake` so SAM voxels and
    prebake voxels can be intersected directly.

    The returned z-range is in world meters (not voxel indices) so the
    matcher's z gap gate operates in a uniform unit.
    """
    if world_xyz_cloud.shape[0] == 0:
        return np.empty((0, 3), dtype=np.int32), (float("inf"), float("-inf"))
    xs = world_xyz_cloud[:, 0]
    ys = world_xyz_cloud[:, 1]
    zs = world_xyz_cloud[:, 2]
    z_idx = np.floor(zs / voxel_length_m).astype(np.int32)
    col_idx = np.floor((xs - tile.x_min) / voxel_length_m).astype(np.int32)
    row_idx = np.floor((ys - tile.y_min) / voxel_length_m).astype(np.int32)
    voxels = np.stack([z_idx, row_idx, col_idx], axis=1)
    voxels = np.unique(voxels, axis=0)
    return voxels, (float(zs.min()), float(zs.max()))


def project_mask_to_tile_cells_ortho(
    pixel_mask: np.ndarray,
    *,
    view_corners_xy: tuple,
    tile: TileFrame,
    min_pixels: int | None = None,
) -> TileProjectedMask | None:
    """Orthographic counterpart of :func:`project_mask_to_tile_cells`.

    The upstream CityNav (``citynav_native``) observation is an
    orthographic, yaw-rotated square warp, not a camera frustum, so
    perspective depth unprojection does not apply. Instead each mask pixel
    maps to world (x, y) by an exact affine over the four view-square
    ground corners ``[FL, FR, BR, BL]`` (== image ``[TL, TR, BR, BL]``,
    the inverse of upstream ``cropclient.crop_image``'s warp). No depth
    buffer is involved (the ground plane is the projection surface).

    Returns ``None`` when the mask has fewer than ``min_pixels`` set
    pixels or no projected cell lands inside ``tile`` — same drop
    semantics as the depth path.
    """
    mask = np.asarray(pixel_mask, dtype=bool)
    threshold = (
        int(min_pixels) if min_pixels is not None else _default_min_valid_depth_pixels()
    )
    rr, cc = np.where(mask)
    if rr.size < threshold:
        return None

    (flx, fly), (frx, fry), _br, (blx, bly) = (
        (float(view_corners_xy[0][0]), float(view_corners_xy[0][1])),
        (float(view_corners_xy[1][0]), float(view_corners_xy[1][1])),
        view_corners_xy[2],
        (float(view_corners_xy[3][0]), float(view_corners_xy[3][1])),
    )
    h, w = mask.shape
    u = cc.astype(np.float64) / max(w - 1, 1)
    v = rr.astype(np.float64) / max(h - 1, 1)
    # world = FL + u*(FR-FL) + v*(BL-FL); exact (the square is a
    # parallelogram, so the bilinear map is affine).
    xs = flx + u * (frx - flx) + v * (blx - flx)
    ys = fly + u * (fry - fly) + v * (bly - fly)

    H, W = tile.grid_shape
    col_idx = np.rint((xs - tile.x_min) / tile.cell_size_m - 0.5).astype(np.int64)
    row_idx = np.rint((ys - tile.y_min) / tile.cell_size_m - 0.5).astype(np.int64)
    in_bounds = (row_idx >= 0) & (row_idx < H) & (col_idx >= 0) & (col_idx < W)
    if not np.any(in_bounds):
        return None

    grid_mask = np.zeros((H, W), dtype=bool)
    grid_mask[row_idx[in_bounds], col_idx[in_bounds]] = True
    gr_rows, gr_cols = np.where(grid_mask)
    centroid_row = int(round(float(gr_rows.mean())))
    centroid_col = int(round(float(gr_cols.mean())))
    world_cx = tile.x_min + (centroid_col + 0.5) * tile.cell_size_m
    world_cy = tile.y_min + (centroid_row + 0.5) * tile.cell_size_m
    cells = [[int(r), int(c)] for r, c in zip(gr_rows.tolist(), gr_cols.tolist())]
    return TileProjectedMask(
        grid_mask=grid_mask,
        cells=cells,
        centroid_rc=(centroid_row, centroid_col),
        cell_count=len(cells),
        centroid_xy=(world_cx, world_cy),
    )


def project_mask_to_world_ortho(
    pixel_mask: np.ndarray,
    *,
    depth: np.ndarray | None,
    altitude_m: float,
    view_corners_xy: tuple,
    min_valid_depth_pixels: int | None = None,
    return_xy_cloud: bool = False,
    return_xyz_cloud: bool = False,
    tile: TileFrame | None = None,
) -> ProjectedMask | None:
    """Orthographic counterpart of :func:`project_mask_to_world`.

    The upstream CityNav (``citynav_native``) observation is an
    orthographic, yaw-rotated square warp, not a camera frustum, so
    there is no ``SensorSpec`` and the perspective depth unprojection
    does not apply. Each mask pixel's world (x, y) is an exact affine
    over the four view-square ground corners ``[FL, FR, BR, BL]``
    (== image ``[TL, TR, BR, BL]``) — the inverse of upstream
    ``cropclient.crop_image``'s warp. The warp is a purely planar 2-D
    affine (the square is a parallelogram, no z-perspective skew), so
    the bilinear map below is exact, not an approximation; the
    corner/yaw invariants were verified against the upstream warp.

    World z comes from depth: upstream stores ``depth = altitude − height``
    (``_upstream_cropclient.py``: ``cropped = pose.z − raster``), so
    ``world_z = altitude_m − depth`` recovers the raster height. Upstream
    ships depth at a different resolution than the RGB the mask lives in
    (224×224 RGB, 256×256 depth); both warp the same view square, so each
    mask pixel's normalised ``(u, v)`` is sampled in the depth grid by
    nearest-neighbour rather than requiring equal shapes.

    Returns a ``ProjectedMask`` matching the perspective path's shape
    (``world_xy``, ``n_valid_pixels``, optional ``world_xy_cloud`` /
    ``world_xyz_cloud`` / ``tile_cells``). Drop semantics mirror
    :func:`project_mask_to_world`: ``None`` when ``depth`` is absent or
    fewer than ``min_valid_depth_pixels`` mask pixels have finite,
    positive depth. There is no ``max_range_m`` gate (no sensor in the
    orthographic path).
    """
    if depth is None:
        return None
    mask = np.asarray(pixel_mask, dtype=bool)
    depth_arr = np.asarray(depth, dtype=np.float32)
    depth2d = depth_arr if depth_arr.ndim == 2 else depth_arr[:, :, 0]
    threshold = (
        int(min_valid_depth_pixels)
        if min_valid_depth_pixels is not None
        else _default_min_valid_depth_pixels()
    )
    rr, cc = np.where(mask)
    if rr.size == 0:
        return None

    (flx, fly), (frx, fry), _br, (blx, bly) = (
        (float(view_corners_xy[0][0]), float(view_corners_xy[0][1])),
        (float(view_corners_xy[1][0]), float(view_corners_xy[1][1])),
        view_corners_xy[2],
        (float(view_corners_xy[3][0]), float(view_corners_xy[3][1])),
    )
    h, w = mask.shape
    u = cc.astype(np.float64) / max(w - 1, 1)
    v = rr.astype(np.float64) / max(h - 1, 1)
    # world = FL + u*(FR-FL) + v*(BL-FL); exact (the square is a
    # parallelogram, so the bilinear map is affine).
    xs = flx + u * (frx - flx) + v * (blx - flx)
    ys = fly + u * (fry - fly) + v * (bly - fly)

    # Upstream CityNav ships the depth raster at a different resolution
    # than the RGB the mask lives in (224x224 RGB vs 256x256 depth). Both
    # warp the *same* view square, so a mask pixel's normalised (u, v)
    # addresses the same world point in either grid. Sample depth at that
    # normalised location by nearest-neighbour (depth must not blend
    # across building/ground discontinuities).
    hd, wd = depth2d.shape
    dr = np.clip(np.rint(v * (hd - 1)).astype(np.int64), 0, hd - 1)
    dc = np.clip(np.rint(u * (wd - 1)).astype(np.int64), 0, wd - 1)
    d = depth2d[dr, dc]
    finite = np.isfinite(d) & (d > 0.0)
    n_valid = int(finite.sum())
    if n_valid < threshold:
        return None
    xs = xs[finite]
    ys = ys[finite]
    zs = altitude_m - d[finite]
    world_xy = (float(xs.mean()), float(ys.mean()))
    cloud: np.ndarray | None = None
    if return_xy_cloud:
        cloud = np.stack([xs, ys], axis=1).astype(np.float32, copy=False)
    xyz_cloud: np.ndarray | None = None
    if return_xyz_cloud:
        xyz_cloud = np.stack([xs, ys, zs], axis=1).astype(np.float32, copy=False)
    tile_cells: np.ndarray | None = None
    if tile is not None:
        H, W = tile.grid_shape
        col_idx = np.rint((xs - tile.x_min) / tile.cell_size_m - 0.5).astype(np.int64)
        row_idx = np.rint((ys - tile.y_min) / tile.cell_size_m - 0.5).astype(np.int64)
        in_bounds = (row_idx >= 0) & (row_idx < H) & (col_idx >= 0) & (col_idx < W)
        if np.any(in_bounds):
            grid = np.zeros((H, W), dtype=bool)
            grid[row_idx[in_bounds], col_idx[in_bounds]] = True
            gr, gc = np.where(grid)
            tile_cells = np.stack(
                [gr.astype(np.int32, copy=False), gc.astype(np.int32, copy=False)],
                axis=1,
            )
    return ProjectedMask(
        world_xy=world_xy,
        n_valid_pixels=n_valid,
        world_xy_cloud=cloud,
        world_xyz_cloud=xyz_cloud,
        tile_cells=tile_cells,
    )


# ---------------------------------------------------------------------------
# Axis-aligned orthographic helpers (world_state mask-cache benchmark only)
# ---------------------------------------------------------------------------


