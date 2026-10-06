"""Pixel -> world (x, y) projection for the ortho observation.

The crop is orthographic, so pixel -> world inverts the yaw-rotated
view-square affine over ``Observation.ortho_view_corners_xy``. Every
entry point takes a :class:`worlds.util.mask_region.MaskRegion`, so the
scan costs what the object costs rather than what the sensor's
resolution costs:

- ``project_mask_to_world_ortho`` returns world geometry (centroid,
  optional xy/xyz clouds, the tile cells it covers) for a detection, from
  the mask pixels with valid depth. Used by the SAM 3.1 detect client to
  stamp world geometry onto a ``DetectedObject``. A detection whose mask
  has fewer than ``min_valid_depth_pixels`` valid samples is dropped
  entirely, since synthesising its world coordinates from a flat-ground
  fallback would be unreliable.
- ``world_contour_from_region`` traces the mask at native pixel
  precision through the same affine, for the sub-cell footprint polygon.
- ``frame_px_of_world`` / ``footprint_region`` run the affine the other
  way, for a map feature's footprint on the frame.

Every one of them reads the affine from :func:`frame_px_to_world`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from worlds.sws.spatial import cell_centre_xy
from worlds.util.mask_region import MaskRegion


@dataclass
class TileProjectedMask:
    """A detection's footprint on the tile grid: the cells its mask pixels
    with valid depth cover."""

    grid_mask: np.ndarray  # (tile_H, tile_W) bool


@dataclass
class ProjectedMask:
    """Per-mask projection result.

    ``world_xy`` is the mean (east, north) of the projected mask pixels.
    ``tile_cells`` is the projected mask rasterised onto the tile grid as
    an ``(N, 2) int32`` array of (row, col) positions; populated when the
    caller passes a ``tile`` (TileFrame) and ``None`` otherwise. The
    downstream mask-IoU re-identification reads ``tile_cells``. AABB
    envelopes are not carried because thin diagonal features have
    AABBs that swallow unrelated detections.
    """

    world_xy: tuple[float, float]
    n_valid_pixels: int
    # Per-valid-mask-pixel world (x, y), shape ``(n_valid_pixels, 2)``,
    # float32. Used by callers that need to re-project the mask through
    # a different 2D frame for visualization at pixel fidelity. None means the caller asked the adapter to
    # skip computing it (default in the runtime hot path, where the
    # centroid + tile_cells are all the re-id matcher needs).
    world_xy_cloud: np.ndarray | None = None
    # Per-valid-mask-pixel world (x, y, z), shape ``(n_valid_pixels, 3)``,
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
    tile-grid row/col are tile-aligned, so voxel sets from different
    frames can be intersected directly.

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
    """Frame ``(row, col)`` pixels to world ``(x, y)`` metres over the
    view-square ground corners: ``world = FL + u*(FR-FL) + v*(BL-FL)`` with
    ``u = col/(w-1)``, ``v = row/(h-1)``. Exact, the square being a
    parallelogram (the inverse of upstream ``cropclient.crop_image``'s warp);
    no depth is involved, the ground plane being the projection surface."""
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
    """A map feature's ``(row, col)`` tile cells as a frame-pixel mask.

    Each cell centre is carried into the frame through
    :func:`frame_px_of_world` and drawn as a square of the cell's size in
    pixels, all squares in one fill call, on a buffer the size of the
    footprint's pixel box. ``None`` when no cell lands in the frame or the
    view corners are degenerate.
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
    grid = np.zeros((H, W), dtype=bool)
    grid[row_idx[in_bounds], col_idx[in_bounds]] = True
    gr, gc = np.where(grid)
    return np.stack([gr.astype(np.int32, copy=False), gc.astype(np.int32, copy=False)], axis=1)


def project_mask_to_world_ortho(
    region: MaskRegion,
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

    The ortho observation is an orthographic, yaw-rotated square warp (a
    ground-plane projection, so there is no ``SensorSpec`` and the
    perspective depth unprojection does not apply). Each mask pixel's world (x, y) is an exact affine
    over the four view-square ground corners ``[FL, FR, BR, BL]``
    (== image ``[TL, TR, BR, BL]``): the inverse of upstream
    ``cropclient.crop_image``'s warp. The warp is a purely planar 2-D
    affine (the square is a parallelogram, no z-perspective skew), so
    the bilinear map below is exact to floating-point precision; the
    corner/yaw invariants were verified against the upstream warp.

    World z comes from depth: the crop stores ``depth = altitude − height``,
    so ``world_z = altitude_m − depth`` recovers the raster height. Depth
    need not share the RGB's resolution: both warp the same view square, so
    each mask pixel's normalised ``(u, v)`` is sampled in the depth grid by
    nearest-neighbour.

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
    depth_arr = np.asarray(depth, dtype=np.float32)
    depth2d = depth_arr if depth_arr.ndim == 2 else depth_arr[:, :, 0]
    threshold = (
        int(min_valid_depth_pixels)
        if min_valid_depth_pixels is not None
        else _default_min_valid_depth_pixels()
    )
    rr, cc = region.rows_cols()
    if rr.size == 0:
        return None
    xs, ys = frame_px_to_world(rr, cc, region.frame_shape, view_corners_xy)
    h, w = region.frame_shape
    u = cc.astype(np.float64) / max(w - 1, 1)
    v = rr.astype(np.float64) / max(h - 1, 1)

    # Depth need not share the RGB's resolution. Both warp the *same* view
    # square, so a mask pixel's normalised (u, v) addresses the same world
    # point in either grid. Sample depth at that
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
    tile_cells = _tile_cells(xs, ys, tile) if tile is not None else None
    return ProjectedMask(
        world_xy=world_xy,
        n_valid_pixels=n_valid,
        world_xy_cloud=cloud,
        world_xyz_cloud=xyz_cloud,
        tile_cells=tile_cells,
    )


def world_contour_from_region(
    region: MaskRegion,
    view_corners_xy: tuple,
    *,
    max_vertices: int = 16,
    epsilon_frac: float = 0.015,
) -> list[list[float]] | None:
    """WORLD_CONTOUR from a native-res crop-pixel mask — ORTHO path only.

    The fine (sub-cell) counterpart of the tile-cell rasterisation:
    instead of rasterising onto the 2 m tile grid (which quantises a car's
    orientation to 0/90 garbage), trace the mask's largest external contour at
    NATIVE pixel precision, simplify it (``cv2.approxPolyDP``, epsilon ~1.5% of
    the perimeter), and map crop-px -> world metres via the SAME exact
    view-square affine the ortho projector uses (``world = FL + u*(FR-FL) +
    v*(BL-FL)``, u = col/(w-1), v = row/(h-1)); the square's axis-aligned
    extent alone is NOT sufficient because the crop may be yaw-rotated. Decimated to ``max_vertices`` (uniform stride), rounded to
    2 dp, and returned CLOSED — the chain ends on the vertex it started from,
    which is how a reader tells a ring from a way.

    Returns ``None`` when cv2 is unavailable (graceful degrade: ``cells`` still
    flow, the node just gets no fine contour), when the mask/corners are
    degenerate, or when the simplified contour has < 3 vertices.
    """
    try:
        import cv2
    except ImportError:
        return None

    if view_corners_xy is None:
        return None
    if not region.crop.any():
        return None

    # Trace the CROP and shift back. cv2's contour is translation-invariant
    # and its border handling matches, so this is the same polygon, found
    # without touching the frame.
    contours, _hier = cv2.findContours(
        region.crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3:
        return None
    eps = float(epsilon_frac) * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
    if approx.shape[0] < 3:
        return None
    if approx.shape[0] > max_vertices:
        stride = int(np.ceil(approx.shape[0] / max_vertices))
        approx = approx[::stride]
        if approx.shape[0] < 3:
            return None

    # Normalised by the FRAME, which is why a region carries its frame shape.
    # cv2 contour points are (x=col, y=row), crop-relative until shifted.
    r0, c0 = region.bbox[0], region.bbox[1]
    xs, ys = frame_px_to_world(
        approx[:, 1].astype(np.float64) + r0,
        approx[:, 0].astype(np.float64) + c0,
        region.frame_shape,
        view_corners_xy,
    )
    ring = [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)]
    # A traced mask boundary ENCLOSES, and the chain says so by returning to
    # its first vertex — the one rule that tells a ring from a way, so nothing
    # downstream has to know this contour came from a pixel mask.
    return ring + [list(ring[0])]
