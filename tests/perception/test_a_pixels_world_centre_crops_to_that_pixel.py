"""The ortho crop samples a world point at the ortho pixel whose centre it is.

Ortho pixel ``(row i, col j)`` covers the 0.1 m square whose centre is
``(x_min + (j + 0.5)/ppm, y_min + (H - i - 0.5)/ppm)``. A crop centred on that
point reads the pixel's own value at its centre, not a blend with the
neighbours half a pixel away.
"""

from __future__ import annotations

import numpy as np

from worlds.perception.observation import crop_ortho_observation
from worlds.perception.ortho import camera_model


def test_a_crop_centred_on_a_pixels_world_centre_reads_that_pixel(monkeypatch):
    h, w, ppm, x_min, y_min = 60, 80, 10.0, 100.0, 200.0
    row, col = 25, 37
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[row, col] = (240, 0, 0)
    height = np.zeros((h, w), np.float32)
    height[row, col] = 0.5
    ortho = {
        "rgb": rgb, "height": height, "alpha": np.full((h, w), 255, np.uint8),
        "x_min": x_min, "y_min": y_min, "px_per_m": ppm,
    }
    monkeypatch.setattr(camera_model, "load_ortho_or_rasters", lambda *a, **k: ortho)

    centre = (x_min + (col + 0.5) / ppm, y_min + (h - row - 0.5) / ppm)
    # A 2.1 m side is 21 output pixels, so the crop's centre pixel is (10, 10).
    out = crop_ortho_observation(
        map_name="synthetic", pose_xy=centre, altitude_m=1.05, yaw_deg=0.0, ground_z=0.0,
        rgbd_dir="unused",
    )
    assert out["rgb"].shape[:2] == (21, 21)
    assert tuple(out["rgb"][10, 10]) == (240, 0, 0)
    assert abs(float(out["depth"][10, 10]) - (1.05 - 0.5)) < 1e-6
