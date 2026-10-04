"""A camera frame as the observation the projector reads.

The bench observes by cropping the ortho over the view square at a pose. A
flight observes with a camera: the recorder's latest frame, posed by the
receiver. This module builds the same :class:`Observation` from that frame,
with the geometry the frame's own pose and sensor imply, so the segmenter,
the projector, the graph fold, and the Examiner read it exactly as they
read an ortho crop.

The ground footprint is the sensor's field of view at the fix's height
above the tile floor: ``2·h·tan(hfov/2)`` across track by ``2·h·tan(vfov/2)``
along track, yaw-rotated, corners ``[FL, FR, BR, BL]`` in the convention
:func:`worlds.perception.observation.view_square_corners_xy` fixes (image
top row is the vehicle's front, image left column its left). A 90 degree
square sensor reproduces the bench's view square exactly, which
``tests/test_live_observation_corners.py`` pins.

With ``north_up`` the frame is turned by the heading before anything reads
it, so the model sees every frame the way the bench renders its crops:
north at the top, the way a map is read. The pixels are rotated about the
frame's centre and the canvas grown to hold them; the projection corners
become the footprint's north-aligned bounding box (the frame's ground
sample is the same along both axes, so the grown canvas maps to that box
by one affine), and the canvas the rotation left empty carries zero depth,
which the projector drops, so nothing is placed from it.

ponytail: flat ground at the tile floor under a level airframe. The
projector inverts a planar affine, so depth is ``altitude - GROUND_LEVEL``
everywhere and a rooftop's pixels land where its ground would; warp the
DSM over the corners and fold the receiver's attitude into the yaw and the
corners when rooftop z or the tilt residual at 70 m AGL (h·tan tilt) is
measured to matter.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from worlds.perception.geolocate import TileFrame
from worlds.perception.observation import Observation
from worlds.perception.sensor_spec import SensorSpec


def frame_corners_xy(
    pose_xy: tuple[float, float],
    *,
    half_across_m: float,
    half_along_m: float,
    yaw_deg: float,
) -> list[tuple[float, float]]:
    """The frame's ground rectangle ``[FL, FR, BR, BL]`` in world (x, y).

    Heading 0 is north, clockwise positive, so ``front = (sin, cos)`` and
    ``left = (-cos, sin)`` in (east, north): the same basis the view square
    uses, so the two agree corner for corner when the rectangle is a
    square of the same half-side.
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


def live_observation(
    frame_rgb: np.ndarray,
    *,
    pose_xy: tuple[float, float],
    altitude_m: float,
    yaw_deg: float,
    sensor: SensorSpec,
    ground_z_m: float,
    tile: TileFrame,
    north_up: bool = False,
    corners_xy: Sequence[tuple[float, float]] | None = None,
    upscale_px: int | None = None,
) -> Observation:
    """Wrap one nadir camera frame as the observation at its pose.

    ``altitude_m`` and ``ground_z_m`` are in the tile's datum (the DSM's),
    the frame every other geometry function reads; their difference is the
    height the footprint is sized from. ``frame_rgb`` is ``(h, w, 3)`` uint8
    RGB at the camera's native size. ``upscale_px`` resamples a frame whose
    long side falls short of it by the smallest whole factor that reaches
    it, the regime the ortho crop is read in (``rgb_upscale_px``): the
    segmenter tiles the larger frame at its native input size, so a car of
    thirty pixels becomes one of sixty and is found. ``north_up`` turns the frame by the
    heading first (see the module docstring); the observation then carries
    ``yaw_deg=0`` and the north-aligned corners.

    ``corners_xy`` is the frame's own ground corners ``[FL, FR, BR, BL]``
    when the caller posed it through a chain this function does not hold
    (a boresight, a per-frame registration, a turn already made): they are
    taken as given, the frame is not turned again, and the sensor only
    names the camera.
    """
    rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"live_observation wants an (h, w, 3) RGB frame, got {rgb.shape}")
    if upscale_px and max(rgb.shape[:2]) < int(upscale_px):
        factor = -(-int(upscale_px) // max(rgb.shape[:2]))
        from PIL import Image  # noqa: PLC0415

        rgb = np.asarray(Image.fromarray(rgb).resize(
            (rgb.shape[1] * factor, rgb.shape[0] * factor), Image.LANCZOS), dtype=np.uint8)
    height_m = float(altitude_m) - float(ground_z_m)
    if height_m <= 0.0:
        raise ValueError(
            f"live_observation: altitude {altitude_m} is not above the tile floor {ground_z_m}"
        )
    if corners_xy is not None:
        given = [(float(p[0]), float(p[1])) for p in corners_xy]
        if len(given) != 4:
            raise ValueError(f"corners_xy wants four corners [FL, FR, BR, BL], got {len(given)}")
        xs = [p[0] for p in given]
        ys = [p[1] for p in given]
        h, w = rgb.shape[:2]
        return Observation(
            pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
            altitude_m=float(altitude_m),
            yaw_deg=float(yaw_deg),
            semantic=np.zeros((1, 1), dtype=np.int32),
            height=None,
            fov_m=math.dist(given[0], given[1]),
            world_window=(min(xs), min(ys), max(xs), max(ys)),
            sensor=sensor,
            rgb=rgb,
            depth=np.full((h, w), height_m, dtype=np.float32),
            tile=tile,
            ortho_view_corners_xy=tuple(given),
        )
    half_across = height_m * math.tan(math.radians(sensor.intrinsics.hfov_deg) / 2.0)
    half_along = height_m * math.tan(math.radians(sensor.intrinsics.vfov_deg) / 2.0)
    corners = frame_corners_xy(
        pose_xy, half_across_m=half_across, half_along_m=half_along, yaw_deg=yaw_deg
    )
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    h, w = rgb.shape[:2]
    depth = np.full((h, w), height_m, dtype=np.float32)
    obs_yaw = float(yaw_deg)
    if north_up and abs(float(yaw_deg)) % 360.0 > 1e-9:
        rgb, depth = _turn_north_up(rgb, height_m, float(yaw_deg),
                                    m_per_px=(2.0 * half_across / w, 2.0 * half_along / h))
        corners = [(min(xs), max(ys)), (max(xs), max(ys)), (max(xs), min(ys)), (min(xs), min(ys))]
        obs_yaw = 0.0
    return Observation(
        pose_xy=(float(pose_xy[0]), float(pose_xy[1])),
        altitude_m=float(altitude_m),
        yaw_deg=obs_yaw,
        semantic=np.zeros((1, 1), dtype=np.int32),
        height=None,
        fov_m=(max(xs) - min(xs)) if north_up else 2.0 * half_across,
        world_window=(min(xs), min(ys), max(xs), max(ys)),
        sensor=sensor,
        rgb=rgb,
        depth=depth,
        tile=tile,
        ortho_view_corners_xy=tuple(corners),
    )


def _turn_north_up(
    rgb: np.ndarray, height_m: float, yaw_deg: float, *, m_per_px: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """The frame turned so north is up, and the depth that is zero where the
    turn left the canvas empty. The frame's top is the vehicle's front at
    ``yaw_deg`` clockwise from north, so the picture turns clockwise by that
    angle; the canvas grows to hold the whole frame, which is the footprint's
    north-aligned bounding box at the frame's own ground sample."""
    from PIL import Image  # noqa: PLC0415

    across, along = m_per_px
    if abs(across - along) > 0.01 * max(across, along):
        raise ValueError(
            f"north_up needs one ground sample along both axes; this frame has {across:.4f} "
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
