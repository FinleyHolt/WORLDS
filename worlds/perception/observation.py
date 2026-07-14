"""Pose → cropped observation (citynav_native backend).

``obs.rgb`` / ``obs.depth`` and the view geometry come from upstream
CityNav's own cropclient (pinned submodule); the orthographic raster
channels (semantic/height/alpha) are cropped from the prebuilt raster
(semantic class-id PNG + optional height TIFF) over the view square's
axis-aligned bbox, zero-padded out of bounds, and stay axis-aligned to
world NE (``obs.world_window`` describes their extent). Pixel -> world
for the RGB goes through ``perception.geolocate``'s orthographic
projection over ``obs.ortho_view_corners_xy``.

This module is raster-format agnostic: the caller resolves file paths
for a given map / scene and passes them in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from worlds.perception.sensor_spec import SensorSpec


@dataclass
class BlockObservation:
    """Cached per-scene rasters + world-to-pixel transform."""

    map_name: str
    semantic: np.ndarray  # (H, W) int — class id (or R channel of photo)
    height: np.ndarray | None  # (H, W) float — ground elevation in metres
    x_min: float
    y_min: float
    px_per_m: float  # GSD inverse; 1.0 for a 1 m/px raster
    rgb: np.ndarray | None = None  # (H, W, 3) uint8 — photoreal when present
    alpha: np.ndarray | None = None  # (H, W) uint8 — 0 = nodata

    @property
    def shape(self) -> tuple[int, int]:
        return self.semantic.shape

    def world_to_px(self, x: float, y: float) -> tuple[int, int]:
        """Return (row, col) for a world (x, y). Row grows north-to-south."""
        col = int(round((x - self.x_min) * self.px_per_m))
        # Row 0 is at the top (north); y_min anchors the south edge.
        H = self.semantic.shape[0]
        row = H - 1 - int(round((y - self.y_min) * self.px_per_m))
        return row, col


@dataclass
class Observation:
    """One cropped view around a pose."""

    pose_xy: tuple[float, float]
    altitude_m: float
    yaw_deg: float  # body heading, 0=N, CW-positive; matches worlds.sws.geometry
    semantic: np.ndarray  # (h, w) int
    height: np.ndarray | None  # (h, w) float (None if no height raster)
    fov_m: float
    world_window: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
    sensor: SensorSpec | None = None  # required for camera-derived pixel projection
    rgb: np.ndarray | None = None  # (h, w, 3) uint8 when the block has photoreal data
    alpha: np.ndarray | None = None  # (h, w) uint8 — 0 for nodata pixels
    depth: np.ndarray | None = (
        None  # (h, w) float32 metres along camera +Z; only set by FlightSim
    )
    seg_ids: np.ndarray | None = (
        None  # (h, w) uint16 SensatUrban class ids; only set by FlightSim
    )
    # 2-axis gimbal offsets composed on top of ``sensor.mount_pitch_deg``
    # and ``sensor.world_yaw_deg`` at render time. Stamped here so the
    # geolocate pipeline can reproduce the same composition without the
    # runtime having to thread a separate gimbal state into every
    # projection call. Both default to 0 for fixed-mount sensors.
    gimbal_pitch_deg: float = 0.0
    gimbal_yaw_deg: float = 0.0
    # Per-frame airframe tilt (roll/pitch deviation from level, degrees).
    # Always 0 on the citynav_native path (level-airframe assumption);
    # retained in the schema for serialized-record compatibility.
    airframe_roll_deg: float = 0.0
    airframe_pitch_deg: float = 0.0
    # Optional tile georef. When set, adapters project pixel masks to
    # tile-grid (row, col) cells and stamp ``metadata["tile_cells"]`` on
    # each ``DetectedObject`` for the downstream mask-IoU
    # re-identification path.
    tile: "object | None" = None  # perception.geolocate.TileFrame
    # Upstream CityNav (citynav_native backend) view-square ground corners
    # in world (x, y), order [FL, FR, BR, BL] == image [TL, TR, BR, BL].
    # ``perception.geolocate``'s orthographic projection inverts the
    # yaw-rotated view-square affine over these corners (the upstream
    # model is orthographic, so no perspective unprojection applies).
    ortho_view_corners_xy: tuple | None = None
    # Source video frame index; always ``None`` on the citynav_native
    # path. Retained in the schema for serialized-record compatibility.
    frame_idx: int | None = None


def load_block_rasters(
    *,
    map_name: str,
    png_path: Path,
    tiff_path: Path | None,
    x_min: float,
    y_min: float,
    px_per_m: float = 1.0,
    grid_shape: tuple[int, int] | None = None,
) -> BlockObservation:
    """Open a semantic PNG (+ optional height TIFF) and build a BlockObservation.

    If ``png_path`` is missing and ``grid_shape`` is set, returns a zero-filled
    BlockObservation so crop_observation still produces a valid world window
    for synthetic perception (which reads GT directly and ignores the raster).
    Real perception tiers must ensure the PNG exists before calling.
    """
    try:
        from PIL import Image
    except ImportError as e:
        raise RuntimeError("Pillow required to read perception rasters") from e

    if not png_path.exists():
        if grid_shape is None:
            raise FileNotFoundError(
                f"Missing rasterized tile: {png_path} and no grid_shape fallback"
            )
        return BlockObservation(
            map_name=map_name,
            semantic=np.zeros(grid_shape, dtype=np.int32),
            height=None,
            x_min=x_min,
            y_min=y_min,
            px_per_m=px_per_m,
        )

    img = Image.open(png_path)
    arr = np.asarray(img)
    rgb: np.ndarray | None = None
    alpha: np.ndarray | None = None
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.uint8)
        if arr.shape[2] == 4:
            alpha = arr[..., 3].astype(np.uint8)
        semantic = arr[..., 0].astype(np.int32)
    else:
        semantic = arr.astype(np.int32)

    height = None
    if tiff_path is not None and tiff_path.exists():
        height = _read_height_tiff(tiff_path)

    return BlockObservation(
        map_name=map_name,
        semantic=semantic,
        height=height,
        x_min=x_min,
        y_min=y_min,
        px_per_m=px_per_m,
        rgb=rgb,
        alpha=alpha,
    )


def _read_height_tiff(path: Path) -> np.ndarray | None:
    """Read a height-map TIFF, tolerating GeoTIFF + plain TIFF variants.

    PIL refuses many scientific (float64, multi-sample) GeoTIFFs. tifffile
    handles both; fall back to rasterio if tifffile missing. Returns None
    if every reader declines.
    """
    try:
        import tifffile

        arr = tifffile.imread(str(path))
        return np.asarray(arr).astype(np.float32)
    except Exception:
        pass
    try:
        import rasterio  # type: ignore[import-not-found]

        with rasterio.open(str(path)) as ds:
            return ds.read(1).astype(np.float32)
    except Exception:
        pass
    try:
        from PIL import Image

        return np.asarray(Image.open(path)).astype(np.float32)
    except Exception:
        return None


def _maybe_upscale_rgb(
    rgb: np.ndarray | None, rgb_upscale_px: int | None
) -> np.ndarray | None:
    """Deterministically resample an RGB crop to ``rgb_upscale_px`` square.

    Model-input preprocessing only: the *sensor* is unchanged. The crop is
    produced byte-faithfully first (the geometry-parity gate sees the
    original), then resampled here with Lanczos (the sharpest standard
    upscaling kernel). This adds no ground information -- it only lifts the
    crop into the input regime the downstream detector / VLM expect, so
    on-image marks and labels stay legible. No-op when the target is
    ``None``, non-positive, or already the crop's size.
    """
    if rgb is None or rgb_upscale_px is None:
        return rgb
    target = int(rgb_upscale_px)
    if target <= 0 or (rgb.shape[0] == target and rgb.shape[1] == target):
        return rgb
    import cv2  # noqa: PLC0415  (lazy: cv2 ships with the citynav_native extra)

    return cv2.resize(rgb, (target, target), interpolation=cv2.INTER_LANCZOS4)


def crop_observation(
    block: BlockObservation,
    pose_xy: tuple[float, float],
    fov_m: float,
    altitude_m: float = 50.0,
    *,
    yaw_deg: float = 0.0,
    observation_backend: str,
    rgbd_dir: Path | str | None = None,
    map_name: str | None = None,
    rgb_upscale_px: int | None = None,
) -> Observation:
    """Crop the observation for one pose (citynav_native backend).

    ``obs.rgb`` / ``obs.depth`` and the view geometry come from the
    byte-faithful upstream CityNav cropclient (orthographic,
    yaw-rotated, altitude-dependent square; side =
    ``2·(altitude_m − GROUND_LEVEL[map])``, 224×224 RGB / 256×256
    depth). ``obs.sensor`` is ``None``; pixel→world goes through the
    orthographic geolocate path. The orthographic semantic/height/alpha
    channels are cropped from the raster over the upstream view
    square's axis-aligned bbox so they cover the same ground as the
    RGB; out-of-bounds regions are zero-padded. ``fov_m`` is unused by
    this backend (the view square is altitude-driven); it stays in the
    signature to satisfy the caller's positional interface. When ``rgb_upscale_px`` is set, the
    byte-faithful 224 crop is produced first (geometry-parity gate
    unaffected), then deterministically Lanczos-resampled to
    ``rgb_upscale_px`` square as model-input preprocessing -- the
    sensor stays 224 and ``depth`` / ``ortho_view_corners_xy`` are
    untouched (pixel→world keys off normalised coords, so geometry is
    scale-invariant).
    """
    H, W = block.shape

    if observation_backend == "citynav_native":
        from worlds.perception.citynav_native import crop_citynav_native

        if rgbd_dir is None or map_name is None:
            raise ValueError(
                "observation_backend=citynav_native requires rgbd_dir and "
                "map_name (the upstream data/rgbd_upstream dir + block name)"
            )
        nat = crop_citynav_native(
            map_name=map_name,
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            yaw_deg=yaw_deg,
            rgbd_dir=rgbd_dir,
        )
        nx0, ny0, nx1, ny1 = nat.world_window
        nr_top, nc_left = block.world_to_px(nx0, ny1)
        nr_bot, nc_right = block.world_to_px(nx1, ny0)
        nr_min, nr_max = sorted((nr_top, nr_bot))
        nc_min, nc_max = sorted((nc_left, nc_right))
        nsem = _safe_crop(block.semantic, nr_min, nr_max, nc_min, nc_max, H, W, fill=0)
        nhgt = None
        if block.height is not None:
            nhgt = _safe_crop(
                block.height, nr_min, nr_max, nc_min, nc_max, H, W, fill=0.0
            )
        nalpha = None
        if block.alpha is not None:
            nalpha = _safe_crop(
                block.alpha, nr_min, nr_max, nc_min, nc_max, H, W, fill=0
            )
        return Observation(
            pose_xy=pose_xy,
            altitude_m=altitude_m,
            yaw_deg=yaw_deg,
            sensor=None,
            semantic=nsem,
            height=nhgt,
            fov_m=nat.fov_m,
            world_window=nat.world_window,
            rgb=_maybe_upscale_rgb(nat.rgb, rgb_upscale_px),
            alpha=nalpha,
            depth=nat.depth,
            gimbal_pitch_deg=0.0,
            gimbal_yaw_deg=0.0,
            ortho_view_corners_xy=tuple(nat.view_corners_xy),
        )

    raise ValueError(
        f"unsupported observation_backend={observation_backend!r}; only "
        "'citynav_native' ships in this release"
    )


def crop_observation_batch(
    block: BlockObservation,
    pose_specs: list[dict],
    fov_m: float,
    *,
    sensor: SensorSpec | None = None,
    observation_backend: str,
    rgbd_dir: Path | str | None = None,
    map_name: str | None = None,
    rgb_upscale_px: int | None = None,
) -> list[Observation]:
    """Batch sibling of :func:`crop_observation` for the Phase A sweep.

    There is no batched upstream render (upstream's cropclient is
    cheap cv2); each spec is served by a per-spec
    :func:`crop_observation` call so callers keep one interface.
    ``pose_specs`` is a list of dicts, each carrying ``pose_xy``,
    ``altitude_m``, ``yaw_deg``. ``sensor`` is accepted for interface
    parity and unused (the native crop carries no SensorSpec). Returns
    a list of :class:`Observation` aligned with ``pose_specs``.
    """
    del sensor
    if not pose_specs:
        return []

    if observation_backend == "citynav_native":
        return [
            crop_observation(
                block,
                spec["pose_xy"],
                fov_m,
                altitude_m=float(spec["altitude_m"]),
                yaw_deg=float(spec["yaw_deg"]),
                observation_backend="citynav_native",
                rgbd_dir=rgbd_dir,
                map_name=map_name,
                rgb_upscale_px=rgb_upscale_px,
            )
            for spec in pose_specs
        ]

    raise ValueError(
        f"unsupported observation_backend={observation_backend!r}; only "
        "'citynav_native' ships in this release"
    )


def _safe_crop_rgb(
    arr: np.ndarray,
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    H: int,
    W: int,
) -> np.ndarray:
    out_shape = (r_max - r_min + 1, c_max - c_min + 1, arr.shape[-1])
    out = np.zeros(out_shape, dtype=arr.dtype)
    r0, r1 = max(0, r_min), min(H - 1, r_max)
    c0, c1 = max(0, c_min), min(W - 1, c_max)
    if r1 < r0 or c1 < c0:
        return out
    dr0, dr1 = r0 - r_min, r1 - r_min + 1
    dc0, dc1 = c0 - c_min, c1 - c_min + 1
    out[dr0:dr1, dc0:dc1] = arr[r0 : r1 + 1, c0 : c1 + 1]
    return out


def _safe_crop(
    arr: np.ndarray,
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    H: int,
    W: int,
    *,
    fill: float,
) -> np.ndarray:
    """Crop with zero-padding when the window extends outside the raster."""
    out_shape = (r_max - r_min + 1, c_max - c_min + 1)
    out = np.full(out_shape, fill, dtype=arr.dtype)
    r0, r1 = max(0, r_min), min(H - 1, r_max)
    c0, c1 = max(0, c_min), min(W - 1, c_max)
    if r1 < r0 or c1 < c0:
        return out
    dr0, dr1 = r0 - r_min, r1 - r_min + 1
    dc0, dc1 = c0 - c_min, c1 - c_min + 1
    out[dr0:dr1, dc0:dc1] = arr[r0 : r1 + 1, c0 : c1 + 1]
    return out
