"""Thin adapter over upstream CityNav's cropclient (pinned submodule).

Maps our world/pose convention (yaw 0 = North, CW-positive; world x = East,
y = North) to the upstream ``Pose4D`` (``front = [cos yaw, sin yaw]`` in
east/north) and returns RGB + metric depth + the view-square geometry.

The crop is upstream-byte-faithful: orthographic, yaw-rotated, and
altitude-dependent. The view square's side length in world metres is
``2·(altitude_m − GROUND_LEVEL[map])``; it is warped to ``(224, 224)`` RGB
and ``(256, 256)`` depth by ``cv2.warpPerspective`` exactly as upstream.

This module is robot-agnostic: it imports only the pinned upstream code
and (lazily) ``rasterio``/``cv2``. No ROS, no benchmark, no world_state.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import radians
from pathlib import Path

import numpy as np

from .ground_level import GROUND_LEVEL


@dataclass
class CitynavNativeCrop:
    """Upstream-faithful crop result.

    ``rgb`` is ``(224, 224, 3)`` uint8; ``depth`` is ``(256, 256)`` float32
    metres (``pose.z − height_raster``, last axis squeezed; NOT divided by
    ``max_depth`` — that normalisation is an eval-only upstream detail).
    ``fov_m`` is the view-square side length in world metres. ``world_window``
    is the axis-aligned (x_min, y_min, x_max, y_max) bbox of the four
    yaw-rotated ground corners. ``view_corners_xy`` is the upstream
    [FL, FR, BR, BL] corners in world (x, y) — the geometry-parity gate and
    the orthographic geolocate path consume it.
    """

    rgb: np.ndarray
    depth: np.ndarray
    fov_m: float
    world_window: tuple[float, float, float, float]
    view_corners_xy: list[tuple[float, float]]


def upstream_yaw_rad(yaw_deg: float) -> float:
    """Map our heading (deg, 0 = North, CW-positive) to the upstream yaw (rad).

    Upstream ``front = [cos(yaw), sin(yaw)]`` in world (east, north). Our
    heading θ points along (east, north) = (sin θ, cos θ). Equating gives
    ``yaw = atan2(cos θ, sin θ) = radians(90 − θ)``.

    """
    return radians(90.0 - float(yaw_deg))


def _ensure_cache(rgbd_dir: Path) -> object:
    """Lazy-import upstream's cropclient and prime its image cache once.

    The cropclient comes straight from the pinned upstream checkout
    (see ``_upstream.upstream_root``), so the observation is upstream's
    own code, not a copy.
    """
    from ._upstream import upstream_root  # noqa: PLC0415

    upstream_root()
    try:
        from gsamllavanav.observation import cropclient as cc  # noqa: PLC0415
    except ImportError as exc:  # rasterio / cv2 / tqdm missing
        raise ImportError(
            "observation_backend=citynav_native requires rasterio, "
            "opencv-python, shapely and tqdm. They are declared in "
            "pyproject.toml / environment.yml — install the project "
            "environment into the interpreter that runs the bench."
        ) from exc

    if cc._raster_cache is None:  # idempotent: load_image_cache guards on None
        cc.ORTHO_IMAGE_DIR = Path(rgbd_dir)
        cc.load_image_cache(Path(rgbd_dir))
    return cc


def crop_citynav_native(
    *,
    map_name: str,
    pose_xy: tuple[float, float],
    altitude_m: float,
    yaw_deg: float,
    rgbd_dir: Path | str,
    rgb_shape: tuple[int, int] = (224, 224),
    depth_shape: tuple[int, int] = (256, 256),
) -> CitynavNativeCrop:
    """Render one upstream-faithful CityNav observation.

    Raises ``KeyError`` with a clear message if ``map_name`` has no upstream
    ground level / raster (e.g. a corrupt block excluded upstream).
    """
    if map_name not in GROUND_LEVEL:
        raise KeyError(
            f"citynav_native: map {map_name!r} is not in the upstream "
            f"GROUND_LEVEL table (corrupt/excluded block?). Known blocks: "
            f"{len(GROUND_LEVEL)} entries."
        )

    cc = _ensure_cache(Path(rgbd_dir))
    from gsamllavanav.space import Pose4D, view_area_corners  # noqa: PLC0415

    if map_name not in cc._raster_cache or map_name not in cc._rgb_cache:
        raise KeyError(
            f"citynav_native: no upstream raster for {map_name!r} under "
            f"{rgbd_dir} (expected <map>.tif + <map>.png). Run "
            f"scripts/bake_data.sh (step 1 rasterizes the upstream tiles)."
        )

    ground = float(GROUND_LEVEL[map_name])
    pose = Pose4D(
        float(pose_xy[0]),
        float(pose_xy[1]),
        float(altitude_m),
        upstream_yaw_rad(yaw_deg),
    )

    rgb = cc.crop_image(map_name, pose, rgb_shape, "rgb")
    depth = cc.crop_image(map_name, pose, depth_shape, "depth")
    depth = np.ascontiguousarray(depth[..., 0], dtype=np.float32)

    corners = [(float(p.x), float(p.y)) for p in view_area_corners(pose, ground)]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    side_m = 2.0 * (float(altitude_m) - ground)

    return CitynavNativeCrop(
        rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
        depth=depth,
        fov_m=float(side_m),
        world_window=(min(xs), min(ys), max(xs), max(ys)),
        view_corners_xy=corners,
    )
