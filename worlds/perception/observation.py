"""Pose → the nadir observation over the view square.

``obs.rgb`` and ``obs.depth`` are a nadir warp of the hole-free ortho and its
height over the view square; ``geolocate.project_mask_to_world_ortho``
inverts that affine over ``obs.ortho_view_corners_xy``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Observation:
    """One cropped view around a pose."""

    pose_xy: tuple[float, float]
    altitude_m: float
    # The view's ground corners in world (x, y), [FL, FR, BR, BL] == image
    # [TL, TR, BR, BL] (upstream CityNav's orthographic model).
    ortho_view_corners_xy: tuple
    # The model-input crop SAM and the Examiner read (resampled to rgb_upscale_px).
    rgb: np.ndarray  # (h, w, 3) uint8
    depth: np.ndarray  # (h, w) float32 meters (altitude − height on the ortho crop)
    # The block's tile georef, which masks are projected onto.
    tile: object  # perception.geolocate.TileFrame


def frame_corners_xy(
    pose_xy: tuple[float, float],
    *,
    half_across_m: float,
    half_along_m: float,
    yaw_deg: float,
) -> list[tuple[float, float]]:
    """A ground rectangle's corners ``[FL, FR, BR, BL]`` in world (x, y): a
    camera footprint or CityNav's view square (half-side ``altitude -
    GROUND_LEVEL[map]``). Heading 0 is north, clockwise positive, so
    ``front = (sin, cos)`` and ``left = (-cos, sin)`` in (east, north); at
    due north FL is the north-west corner.
    """
    yaw = math.radians(float(yaw_deg))
    front = np.array([math.sin(yaw), math.cos(yaw)])
    left = np.array([-math.cos(yaw), math.sin(yaw)])
    c = np.array([float(pose_xy[0]), float(pose_xy[1])])
    fb, lr = float(half_along_m), float(half_across_m)
    corners = [
        c + fb * front + lr * left,
        c + fb * front - lr * left,
        c - fb * front - lr * left,
        c - fb * front + lr * left,
    ]
    return [(float(p[0]), float(p[1])) for p in corners]


#: The crop's pixel side cap: 204.8 m of view at the ortho's 0.1 m/px.
MAX_CROP_PX = 2048


def crop_ortho_observation(
    *,
    map_name: str,
    pose_xy: tuple[float, float],
    altitude_m: float,
    yaw_deg: float,
    ground_z: float,
    rgbd_dir: Path | str,
) -> dict:
    """Crop the hole-free ortho (:func:`camera_model.load_ortho_or_rasters`)
    over upstream CityNav's view square (``side = 2*(altitude_m - ground_z)``),
    at the ortho's own resolution capped at :data:`MAX_CROP_PX`; ``depth =
    altitude_m - height``. The geometry is upstream's cropclient's; the
    pixels are hole-free at 0.1 m/px instead of a 224 warp.

    Returns ``{rgb, depth, validity, view_corners_xy, fov_m}``; off-raster
    pixels have ``validity=0`` and ``depth=0``, which the projection drops.
    """
    import cv2

    from worlds.perception.ortho.camera_model import load_ortho_or_rasters

    ortho = load_ortho_or_rasters(map_name, rgbd_dir=rgbd_dir)
    rgb_map, height_map, alpha_map = ortho["rgb"], ortho["height"], ortho["alpha"]
    ox_min, oy_min, ppm = (
        float(ortho["x_min"]),
        float(ortho["y_min"]),
        float(ortho["px_per_m"]),
    )
    H_o = rgb_map.shape[0]

    # View square: side = 2*(altitude - ground); corners [FL,FR,BR,BL].
    half = max(1.0, float(altitude_m) - float(ground_z))
    corners_world = frame_corners_xy(pose_xy, half_across_m=half, half_along_m=half, yaw_deg=yaw_deg)
    view_extent_m = float(2.0 * half)

    # World -> ortho pixel coordinates, row 0 = y_max. Pixel (i, j)'s centre
    # is half a pixel in from its edges: x_min + (j + 0.5)/ppm east,
    # y_min + (H - i - 0.5)/ppm north.
    corners_px = np.array(
        [[(x - ox_min) * ppm - 0.5, (H_o - 0.5) - (y - oy_min) * ppm] for (x, y) in corners_world],
        dtype=np.float32,
    )
    span = int(
        round(
            max(
                float(np.hypot(*(corners_px[1] - corners_px[0]))),
                float(np.hypot(*(corners_px[3] - corners_px[0]))),
            )
        )
    )
    out_w = out_h = max(1, min(span, MAX_CROP_PX))
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(corners_px, dst)
    # Warp from the corners' box (plus INTER_LINEAR's neighbours), not the
    # whole map, which can exceed an OpenCV Mat's 2^31 elements; M composed
    # with the box offset samples exactly the pixels a whole-map warp would.
    pad = 2
    x0 = max(0, int(np.floor(corners_px[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(corners_px[:, 1].min())) - pad)
    x1 = min(int(rgb_map.shape[1]), int(np.ceil(corners_px[:, 0].max())) + pad + 1)
    y1 = min(int(H_o), int(np.ceil(corners_px[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        rgb = np.zeros((out_h, out_w, 3), np.uint8)
        height = np.zeros((out_h, out_w), np.float32)
        validity = np.zeros((out_h, out_w), np.uint8)
    else:
        shift = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_box = np.asarray(M, np.float64) @ shift
        rgb = cv2.warpPerspective(
            np.ascontiguousarray(rgb_map[y0:y1, x0:x1]), M_box, (out_w, out_h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
        height = cv2.warpPerspective(
            np.ascontiguousarray(height_map[y0:y1, x0:x1], np.float32), M_box, (out_w, out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        validity = cv2.warpPerspective(
            np.ascontiguousarray(alpha_map[y0:y1, x0:x1]), M_box, (out_w, out_h), flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    depth = (float(altitude_m) - height).astype(np.float32)
    # No-data (out-of-raster / boundary): 0.0, which the ortho projection's
    # depth gate (d > 0) drops.
    depth[validity == 0] = 0.0
    corners_xy = [(float(x), float(y)) for (x, y) in corners_world]
    return {
        "rgb": np.ascontiguousarray(rgb, np.uint8),
        "depth": depth,
        "validity": np.ascontiguousarray(validity, np.uint8),
        "view_corners_xy": corners_xy,
        "fov_m": view_extent_m,
    }


def resample_to_model_input(rgb: np.ndarray, rgb_upscale_px: int | None) -> np.ndarray:
    """Resample an RGB crop to ``rgb_upscale_px`` square (Lanczos up,
    INTER_AREA down); a no-op for ``None``, non-positive or the same size."""
    if rgb_upscale_px is None:
        return rgb
    target = int(rgb_upscale_px)
    if target <= 0 or (rgb.shape[0] == target and rgb.shape[1] == target):
        return rgb
    import cv2  # lazy: only a resize needs cv2 (opencv-python-headless)

    interp = cv2.INTER_AREA if target < rgb.shape[0] else cv2.INTER_LANCZOS4
    return cv2.resize(rgb, (target, target), interpolation=interp)


def crop_observation(
    pose_xy: tuple[float, float],
    altitude_m: float,
    *,
    rgbd_dir: Path | str,
    map_name: str,
    rgb_upscale_px: int | None,
    tile: object,
) -> Observation:
    """The north-up nadir observation at a pose: :func:`crop_ortho_observation`
    at the block's ``GROUND_LEVEL``, its rgb resampled to ``rgb_upscale_px``.
    """
    from worlds.perception.ortho.ground_level import GROUND_LEVEL

    if map_name not in GROUND_LEVEL:
        raise KeyError(
            f"citynav ortho: map {map_name!r} not in GROUND_LEVEL "
            f"({len(GROUND_LEVEL)} known blocks)."
        )
    oc = crop_ortho_observation(
        map_name=map_name,
        pose_xy=pose_xy,
        altitude_m=altitude_m,
        yaw_deg=0.0,
        ground_z=float(GROUND_LEVEL[map_name]),
        rgbd_dir=rgbd_dir,
    )
    return Observation(
        pose_xy=pose_xy,
        altitude_m=altitude_m,
        rgb=resample_to_model_input(oc["rgb"], rgb_upscale_px),
        depth=oc["depth"],
        tile=tile,
        ortho_view_corners_xy=tuple(oc["view_corners_xy"]),
    )
