"""The ortho crop warps the window's neighbourhood of the raster, never the
whole raster, and an in-raster window samples the pixels a whole-raster warp
does."""
from __future__ import annotations

import cv2
import numpy as np

from worlds.perception.observation import crop_ortho_observation, frame_corners_xy
from worlds.perception.ortho import camera_model


def _ortho(h, w, ppm, x_min, y_min, seed=7):
    rng = np.random.default_rng(seed)
    return {
        "rgb": rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
        "height": rng.uniform(0.0, 5.0, (h, w)).astype(np.float32),
        "alpha": np.full((h, w), 255, np.uint8),
        "x_min": x_min, "y_min": y_min, "px_per_m": ppm,
    }


def test_window_warp_matches_whole_raster_warp(monkeypatch):
    h, w, ppm = 240, 300, 10.0
    ortho = _ortho(h, w, ppm, 100.0, 200.0)
    monkeypatch.setattr(camera_model, "load_ortho_or_rasters", lambda *a, **k: ortho)
    sources: list[tuple[int, ...]] = []
    real = cv2.warpPerspective

    def spy(src, M, dsize, **kw):
        sources.append(tuple(src.shape[:2]))
        return real(src, M, dsize, **kw)

    monkeypatch.setattr(cv2, "warpPerspective", spy)

    pose, alt, yaw = (115.0, 212.0), 8.0, 33.0
    out = crop_ortho_observation(
        map_name="synthetic", pose_xy=pose, altitude_m=alt, yaw_deg=yaw, ground_z=0.0,
        rgbd_dir="unused",
    )

    # The warp saw the corners' box plus its 2 px margin, not the 240 x 300 map.
    corners = frame_corners_xy(pose, half_across_m=alt, half_along_m=alt, yaw_deg=yaw)
    corners_px = np.array(
        [[(x - 100.0) * ppm - 0.5, (h - 0.5) - (y - 200.0) * ppm] for (x, y) in corners], np.float32
    )
    assert corners_px.min() > 0 and corners_px[:, 0].max() < w and corners_px[:, 1].max() < h
    box_h = int(np.ceil(corners_px[:, 1].max())) - int(np.floor(corners_px[:, 1].min())) + 5
    box_w = int(np.ceil(corners_px[:, 0].max())) - int(np.floor(corners_px[:, 0].min())) + 5
    assert len(sources) == 3 and all(s == (box_h, box_w) for s in sources), sources

    # And the pixels are the whole-raster warp's. cv2 interpolates with
    # fixed-point coefficients, so the composed transform lands within 1 LSB.
    n = out["rgb"].shape[0]
    dst = np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], np.float32)
    M = cv2.getPerspectiveTransform(corners_px, dst)
    rgb_ref = real(ortho["rgb"], M, (n, n), flags=cv2.INTER_LINEAR)
    height_ref = real(ortho["height"], M, (n, n), flags=cv2.INTER_LINEAR)
    np.testing.assert_allclose(out["rgb"].astype(int), rgb_ref.astype(int), atol=1)
    np.testing.assert_allclose(out["depth"], alt - height_ref, atol=1e-4)
    assert out["validity"].min() == 255 and out["rgb"].any()


def test_window_off_raster_is_empty(monkeypatch):
    ortho = _ortho(50, 50, 10.0, 0.0, 0.0)
    monkeypatch.setattr(camera_model, "load_ortho_or_rasters", lambda *a, **k: ortho)
    out = crop_ortho_observation(
        map_name="synthetic", pose_xy=(500.0, 500.0), altitude_m=2.0, yaw_deg=0.0,
        ground_z=0.0, rgbd_dir="unused",
    )
    assert not out["rgb"].any() and not out["validity"].any() and not out["depth"].any()
