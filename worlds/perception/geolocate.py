"""Pixel -> world (x, y) projection for the ortho observation.

The crop is orthographic, so pixel -> world inverts the view-square affine
over ``Observation.ortho_view_corners_xy`` (:func:`frame_px_to_world`).
``project_mask_to_world_ortho`` gives a detection's world geometry from its
mask pixels with valid depth; ``frame_px_of_world`` / ``footprint_region``
run the affine the other way, for a map feature's footprint on the frame.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from worlds.sws.graph.voxels import VOXEL_LENGTH_M
from worlds.sws.spatial import cell_centre_xy
from worlds.util.mask_region import MaskRegion


@dataclass
class ProjectedMask:
    """Per-mask projection result."""

    world_xy: tuple[float, float]  # mean (east, north) of the projected pixels
    # Per-valid-pixel world (x, y, z), ``(n_valid, 3)`` float32, for voxelising.
    world_xyz_cloud: np.ndarray
    # The detection's graph footprint: ``(N, 2) int32`` tile (row, col)
    # cells, ``None`` when no point falls on the tile.
    tile_cells: np.ndarray | None


@dataclass
class TileFrame:
    """Minimal tile georef needed to rasterise a projected mask."""

    x_min: float
    y_min: float
    cell_size_m: float
    grid_shape: tuple[int, int]  # (H, W)


# ---------------------------------------------------------------------------
# Depth-aware projection (the runtime ingest path)
# ---------------------------------------------------------------------------


def _default_min_valid_depth_pixels() -> int:
    """``PERCEPTION_MIN_VALID_DEPTH_PIXELS``, default 16, read per call."""
    return int(os.environ.get("PERCEPTION_MIN_VALID_DEPTH_PIXELS", "16"))


def voxelize_world_cloud(
    world_xyz_cloud: np.ndarray,
    tile: TileFrame,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Voxelize a world ``(x, y, z)`` cloud onto the tile-aligned 0.5 m
    lattice (``VOXEL_LENGTH_M``; z_idx 0 is world z in [0, 0.5)).

    Returns ``(voxels, (z_min_m, z_max_m))``: unique ``(N, 3) int32``
    ``(z_idx, row, col)`` rows, and the z range in world metres.
    """
    xs = world_xyz_cloud[:, 0]
    ys = world_xyz_cloud[:, 1]
    zs = world_xyz_cloud[:, 2]
    z_idx = np.floor(zs / VOXEL_LENGTH_M).astype(np.int32)
    col_idx = np.floor((xs - tile.x_min) / VOXEL_LENGTH_M).astype(np.int32)
    row_idx = np.floor((ys - tile.y_min) / VOXEL_LENGTH_M).astype(np.int32)
    voxels = np.stack([z_idx, row_idx, col_idx], axis=1)
    voxels = np.unique(voxels, axis=0)
    return voxels, (float(zs.min()), float(zs.max()))


def _corner_frame(view_corners_xy: tuple) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """The view square's ``FL`` corner and its two edge vectors: ``FL→FR``
    along the frame's top row and ``FL→BL`` down its left column (the
    corners are ``[FL, FR, BR, BL]`` == image ``[TL, TR, BR, BL]``)."""
    flx, fly = float(view_corners_xy[0][0]), float(view_corners_xy[0][1])
    frx, fry = float(view_corners_xy[1][0]), float(view_corners_xy[1][1])
    blx, bly = float(view_corners_xy[3][0]), float(view_corners_xy[3][1])
    return (flx, fly), (frx - flx, fry - fly), (blx - flx, bly - fly)


def frame_px_to_world(
    rows: np.ndarray,
    cols: np.ndarray,
    frame_shape: tuple[int, int],
    view_corners_xy: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame ``(row, col)`` pixels to world ``(x, y)`` metres:
    ``world = FL + u*(FR-FL) + v*(BL-FL)`` with ``u = col/(w-1)``,
    ``v = row/(h-1)``; exact for the parallelogram view square (the inverse
    of upstream ``cropclient.crop_image``'s warp)."""
    (x0, y0), (ux, uy), (vx, vy) = _corner_frame(view_corners_xy)
    h, w = frame_shape
    u = np.asarray(cols, dtype=np.float64) / max(w - 1, 1)
    v = np.asarray(rows, dtype=np.float64) / max(h - 1, 1)
    return x0 + u * ux + v * vx, y0 + u * uy + v * vy


def frame_px_of_world(
    view_corners_xy: tuple,
    frame_shape: tuple[int, int],
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """World ``(x, y)`` metres to frame ``(row, col)`` pixels: the inverse of
    :func:`frame_px_to_world`. Pixels may fall outside the frame; the caller
    clips."""
    (x0, y0), (ux, uy), (vx, vy) = _corner_frame(view_corners_xy)
    h, w = frame_shape
    a = np.array([[ux, vx], [uy, vy]], dtype=np.float64)
    rhs = np.stack([np.asarray(xs, dtype=np.float64) - x0, np.asarray(ys, dtype=np.float64) - y0])
    uv = np.linalg.solve(a, rhs)
    cols = uv[0] * max(w - 1, 1)
    rows = uv[1] * max(h - 1, 1)
    return rows, cols


def footprint_region(
    cells: np.ndarray,
    bounds_min: tuple[float, float],
    cell_size_m: float,
    view_corners_xy: tuple,
    frame_shape: tuple[int, int],
) -> "MaskRegion | None":
    """A map feature's ``(row, col)`` tile cells as a frame-pixel mask, each
    cell drawn as a square of its size around its projected centre. ``None``
    when no cell lands in the frame or the view corners are degenerate.
    """
    import cv2

    cells = np.asarray(cells)
    if cells.size == 0:
        return None
    h, w = frame_shape
    _fl, (ux, uy), (vx, vy) = _corner_frame(view_corners_xy)
    side_u = float(np.hypot(ux, uy)) or 1.0
    side_v = float(np.hypot(vx, vy)) or 1.0
    half = max(1.0, min(cell_size_m * (w - 1) / side_u, cell_size_m * (h - 1) / side_v) / 2.0)
    wx, wy = cell_centre_xy(
        cells[:, 0].astype(np.float64), cells[:, 1].astype(np.float64), bounds_min, cell_size_m
    )
    try:
        rows, cols = frame_px_of_world(view_corners_xy, frame_shape, wx, wy)
    except np.linalg.LinAlgError:
        return None
    keep = (rows > -half) & (rows < h - 1 + half) & (cols > -half) & (cols < w - 1 + half)
    if not np.any(keep):
        return None
    rows, cols = rows[keep], cols[keep]
    r0 = max(0, int(np.floor(rows.min() - half)))
    r1 = min(h - 1, int(np.ceil(rows.max() + half)))
    c0 = max(0, int(np.floor(cols.min() - half)))
    c1 = min(w - 1, int(np.ceil(cols.max() + half)))
    if r1 < r0 or c1 < c0:
        return None
    buf = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.uint8)
    x, y = cols - c0, rows - r0
    quads = np.stack(
        [
            np.stack([x - half, y - half], axis=1),
            np.stack([x + half, y - half], axis=1),
            np.stack([x + half, y + half], axis=1),
            np.stack([x - half, y + half], axis=1),
        ],
        axis=1,
    )
    cv2.fillPoly(buf, [q for q in np.rint(quads).astype(np.int32)], 1)
    if not buf.any():
        return None
    return MaskRegion(crop=buf.astype(bool), bbox=(r0, c0, r1, c1), frame_shape=(h, w))


def _tile_cells(xs: np.ndarray, ys: np.ndarray, tile: TileFrame) -> np.ndarray | None:
    """The tile cells world points fall in, as ``(N, 2) int32`` unique
    ``(row, col)`` rows in row-major order; ``None`` when none is inside the
    tile."""
    H, W = tile.grid_shape
    col_idx = np.rint((xs - tile.x_min) / tile.cell_size_m - 0.5).astype(np.int64)
    row_idx = np.rint((ys - tile.y_min) / tile.cell_size_m - 0.5).astype(np.int64)
    in_bounds = (row_idx >= 0) & (row_idx < H) & (col_idx >= 0) & (col_idx < W)
    if not np.any(in_bounds):
        return None
    cells = np.stack([row_idx[in_bounds], col_idx[in_bounds]], axis=1)
    return np.unique(cells, axis=0).astype(np.int32)


def project_mask_to_world_ortho(
    region: MaskRegion,
    *,
    depth: np.ndarray,
    altitude_m: float,
    view_corners_xy: tuple,
    tile: TileFrame,
    min_valid_depth_pixels: int | None = None,
) -> ProjectedMask | None:
    """A mask's world geometry over the view square.

    World (x, y) is :func:`frame_px_to_world`; ``world_z = altitude_m -
    depth`` (the crop stores ``depth = altitude - height``). Depth may have
    another resolution than the RGB: each pixel's normalised ``(u, v)`` is
    sampled in it by nearest-neighbour. ``None`` when fewer than
    ``max(min_valid_depth_pixels, 1)`` mask pixels have finite, positive depth.
    """
    depth2d = np.asarray(depth, dtype=np.float32)
    threshold = (
        int(min_valid_depth_pixels)
        if min_valid_depth_pixels is not None
        else _default_min_valid_depth_pixels()
    )
    rr, cc = region.rows_cols()
    xs, ys = frame_px_to_world(rr, cc, region.frame_shape, view_corners_xy)
    h, w = region.frame_shape
    u = cc.astype(np.float64) / max(w - 1, 1)
    v = rr.astype(np.float64) / max(h - 1, 1)

    # Nearest-neighbour: depth must not blend across building/ground edges.
    hd, wd = depth2d.shape
    dr = np.clip(np.rint(v * (hd - 1)).astype(np.int64), 0, hd - 1)
    dc = np.clip(np.rint(u * (wd - 1)).astype(np.int64), 0, wd - 1)
    d = depth2d[dr, dc]
    finite = np.isfinite(d) & (d > 0.0)
    n_valid = int(finite.sum())
    if n_valid < max(threshold, 1):
        return None
    xs = xs[finite]
    ys = ys[finite]
    zs = altitude_m - d[finite]
    world_xy = (float(xs.mean()), float(ys.mean()))
    return ProjectedMask(
        world_xy=world_xy,
        world_xyz_cloud=np.stack([xs, ys, zs], axis=1).astype(np.float32, copy=False),
        tile_cells=_tile_cells(xs, ys, tile),
    )
