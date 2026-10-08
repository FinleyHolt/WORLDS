"""A camera frame as the observation the projector reads.

Builds the same :class:`Observation` the bench's ortho crop gives from a
flight's camera frame, so every reader treats them alike.

The ground footprint is ``2·h·tan(hfov/2)`` across by ``2·h·tan(vfov/2)``
along track at height ``h`` above the tile floor, corners ``[FL, FR, BR, BL]``
(:func:`~worlds.perception.observation.frame_corners_xy`); a 90 degree square
sensor reproduces the bench's view square. The frame is turned north-up
first, the corners become the footprint's north-aligned bounding box, and
the canvas the rotation left empty carries zero depth (dropped by the
projector). The ground is taken as flat at the tile floor under a level
airframe: depth is ``altitude - ground`` everywhere and tilt is ignored.

A caller that posed the frame itself hands its four ground corners: the
frame is then warped by the perspective they give onto a north-up canvas
over their bounding box, so a tilted camera's pixels land where it saw
them, and the canvas the frame does not reach carries zero depth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import Observation, frame_corners_xy
from worlds.perception.sensor_spec import SensorSpec


def live_observation(
    frame_rgb: np.ndarray,
    *,
    pose_xy: tuple[float, float],
    altitude_m: float,
    yaw_deg: float,
    sensor: SensorSpec,
    ground_z_m: float,
    tile: TileFrame,
    corners_xy: Sequence[tuple[float, float]] | None = None,
    upscale_px: int | None = None,
) -> Observation:
    """Wrap one nadir camera frame as the observation at its pose.

    ``altitude_m`` and ``ground_z_m`` are in the tile's (DSM) datum.
    ``frame_rgb`` is ``(h, w, 3)`` uint8 RGB. ``upscale_px`` resamples a
    frame whose long side is shorter by the smallest whole factor reaching
    it, as the ortho crop is (``rgb_upscale_px``), so small objects reach
    the segmenter's tile size. ``corners_xy`` (``[FL, FR, BR, BL]``, where
    the corner pixels' centres meet the ground) come from a caller that
    posed the frame itself; the frame is then rectified onto them
    (:func:`_rectified`).
    """
    rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"live_observation wants an (h, w, 3) RGB frame, got {rgb.shape}")
    factor = 1
    if upscale_px and max(rgb.shape[:2]) < int(upscale_px):
        factor = -(-int(upscale_px) // max(rgb.shape[:2]))
    height_m = float(altitude_m) - float(ground_z_m)
    if height_m <= 0.0:
        raise ValueError(
            f"live_observation: altitude {altitude_m} is not above the tile floor {ground_z_m}"
        )
    if corners_xy is not None:
        given = [(float(p[0]), float(p[1])) for p in corners_xy]
        if len(given) != 4:
            raise ValueError(f"corners_xy wants four corners [FL, FR, BR, BL], got {len(given)}")
        rgb, depth, corners = _rectified(rgb, given, height_m, factor)
        return Observation(
            pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
            altitude_m=float(altitude_m),
            rgb=rgb,
            depth=depth,
            tile=tile,
            ortho_view_corners_xy=tuple(corners),
        )
    if factor > 1:
        from PIL import Image

        rgb = np.asarray(Image.fromarray(rgb).resize(
            (rgb.shape[1] * factor, rgb.shape[0] * factor), Image.LANCZOS), dtype=np.uint8)
    half_across = height_m * math.tan(math.radians(sensor.intrinsics.hfov_deg) / 2.0)
    half_along = height_m * math.tan(math.radians(sensor.intrinsics.vfov_deg) / 2.0)
    corners = frame_corners_xy(
        pose_xy, half_across_m=half_across, half_along_m=half_along, yaw_deg=yaw_deg
    )
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    h, w = rgb.shape[:2]
    depth = np.full((h, w), height_m, dtype=np.float32)
    if abs(float(yaw_deg)) % 360.0 > 1e-9:
        rgb, depth = _turn_north_up(rgb, height_m, float(yaw_deg),
                                    m_per_px=(2.0 * half_across / w, 2.0 * half_along / h))
        corners = [(min(xs), max(ys)), (max(xs), max(ys)), (max(xs), min(ys)), (min(xs), min(ys))]
    return Observation(
        pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
        altitude_m=float(altitude_m),
        rgb=rgb,
        depth=depth,
        tile=tile,
        ortho_view_corners_xy=tuple(corners),
    )


def _rectified(
    rgb: np.ndarray, corners: list[tuple[float, float]], height_m: float, factor: int
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """The frame warped by the perspective its four ground corners give onto
    a north-up canvas over their bounding box, at the frame's mean ground
    sample divided by ``factor``; the depth is zero where the frame does not
    reach. Returns the canvas, its depth and its corners ``[TL, TR, BR, BL]``."""
    import cv2

    h, w = rgb.shape[:2]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    # The shoelace area of the footprint over the pixel-centre grid it spans.
    area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(4)))
    m_per_px = math.sqrt(area / (max(w - 1, 1) * max(h - 1, 1))) / factor
    cw, ch = round((x1 - x0) / m_per_px) + 1, round((y1 - y0) / m_per_px) + 1
    # Corner pixel centres onto where their ground falls on the canvas.
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[(x - x0) / (x1 - x0) * (cw - 1), (y1 - y) / (y1 - y0) * (ch - 1)] for x, y in corners])
    warp = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(rgb, warp, (cw, ch), flags=cv2.INTER_LANCZOS4 if factor > 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    seen = cv2.warpPerspective(np.ones((h, w), np.uint8), warp, (cw, ch), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    depth = np.where(seen > 0, np.float32(height_m), np.float32(0.0)).astype(np.float32)
    return np.ascontiguousarray(out), depth, [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]


def _turn_north_up(
    rgb: np.ndarray, height_m: float, yaw_deg: float, *, m_per_px: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """The frame turned clockwise by ``yaw_deg`` (its top is the vehicle's
    front) so north is up, on a grown canvas, and a depth that is zero where
    the canvas is empty."""
    from PIL import Image

    across, along = m_per_px
    if abs(across - along) > 0.01 * max(across, along):
        raise ValueError(
            f"turning north-up needs one ground sample along both axes; this frame has {across:.4f} "
            f"across and {along:.4f} along (m/px)"
        )
    # PIL turns counter-clockwise by a positive angle.
    turned = Image.fromarray(rgb).rotate(-yaw_deg, resample=Image.Resampling.BILINEAR, expand=True)
    kept = Image.fromarray(np.full(rgb.shape[:2], 255, dtype=np.uint8)).rotate(
        -yaw_deg, resample=Image.Resampling.NEAREST, expand=True
    )
    mask = np.asarray(kept) > 127
    depth = np.where(mask, np.float32(height_m), np.float32(0.0)).astype(np.float32)
    return np.ascontiguousarray(np.asarray(turned), dtype=np.uint8), depth
