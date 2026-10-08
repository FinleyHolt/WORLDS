"""A camera frame is registered on the map's ortho as the station's corrector registered it.

The map is a synthetic texture over a synthetic bake's bounds. A frame is
the map as a tilted camera saw it from a known position; registered at a
pose a few metres off that position, the shift it returns is the way back.
A frame of other ground correlates under ``RESPONSE_MIN`` and is not
registered, with the station's reason. The pinned numbers are the
station's own ``register_frame`` (no pose graph) on the same frames and
poses. Vacuity floor: the shift is a metre or more each way, and the true
pose's own shift is near zero.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from benchmarks.flight.recording import Boresight, ground_corners
from benchmarks.flight.registration import RESPONSE_MIN, MapOrtho

MAP = "synthetic_block"
CAMERA = Boresight(hfov_deg=90.0, vfov_deg=73.7398, mount_pitch_deg=82.0, mount_roll_deg=3.0)
TRUE_XY, AGL = (200.0, 150.0), 40.0
#: The station's register_frame on the frame taken at TRUE_XY, posed 3 m west and 2 m north of it.
STATION_SHIFT, STATION_RESPONSE = (2.9093, -1.6707), 0.9251
#: ... and on the frame of other ground, posed at TRUE_XY.
STATION_OTHER_RESPONSE = 0.3381
ATTITUDE = {"heading_deg": 35.0, "roll_deg": 4.0, "pitch_deg": -2.5}


def _texture(seed: int, size: tuple[int, int]) -> np.ndarray:
    noise = np.random.default_rng(seed).random(size).astype(np.float32)
    gray = cv2.GaussianBlur(noise, (0, 0), 3.0)
    gray = (gray - gray.min()) / (gray.max() - gray.min()) * 255.0
    return np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2)


@pytest.fixture
def ortho(tmp_path, monkeypatch) -> MapOrtho:
    """A 400 x 300 m block at 4 px a metre."""
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path))
    (tmp_path / f"{MAP}_meta.json").write_text(json.dumps(
        {"bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 400.0, "y_max": 300.0}}))
    Image.fromarray(_texture(1, (1200, 1600))).save(tmp_path / "ortho.png")
    return MapOrtho(tmp_path / "ortho.png", MAP)


def _frame(ortho: MapOrtho, xy: tuple[float, float]) -> np.ndarray:
    """The 1024 x 768 frame the camera takes at ``xy``."""
    w, h = 1024, 768
    fx = w / 2.0
    fy = h / (2.0 * np.tan(np.radians(CAMERA.vfov_deg) / 2.0))
    return ortho.view(ground_corners(w, h, fx, fy, CAMERA, xy=xy, agl_m=AGL, **ATTITUDE), w, h)


def test_a_known_shift_is_recovered(ortho):
    frame = _frame(ortho, TRUE_XY)
    off = (-3.0, 2.0)
    got = ortho.register(frame, CAMERA, xy=(TRUE_XY[0] + off[0], TRUE_XY[1] + off[1]), agl_m=AGL, **ATTITUDE)
    assert got["applied"] and got["response"] == pytest.approx(STATION_RESPONSE, abs=1e-4)
    assert (got["shift_e_m"], got["shift_n_m"]) == pytest.approx(STATION_SHIFT, abs=1e-3)
    # The peak is read on a grid of four frame pixels (31 cm of ground here) and
    # turned to metres through the Jacobian at the point under the camera.
    assert got["shift_e_m"] == pytest.approx(-off[0], abs=0.5)
    assert got["shift_n_m"] == pytest.approx(-off[1], abs=0.5)
    at_truth = ortho.register(frame, CAMERA, xy=TRUE_XY, agl_m=AGL, **ATTITUDE)
    assert abs(at_truth["shift_e_m"]) < 0.1 and abs(at_truth["shift_n_m"]) < 0.1


def test_a_frame_the_map_does_not_hold_is_not_registered(ortho):
    other = MapOrtho.__new__(MapOrtho)
    other.__dict__.update(ortho.__dict__, rgb=_texture(2, (1200, 1600)))
    got = ortho.register(_frame(other, TRUE_XY), CAMERA, xy=TRUE_XY, agl_m=AGL, **ATTITUDE)
    assert not got["applied"] and got["response"] < RESPONSE_MIN
    assert got["response"] == pytest.approx(STATION_OTHER_RESPONSE, abs=1e-4)
    assert got["why"] == f"the frame does not register: response {got['response']:.2f} under {RESPONSE_MIN}"
    assert "shift_e_m" not in got


def test_a_frame_reaching_off_the_map_is_not_registered(ortho):
    got = ortho.register(_frame(ortho, TRUE_XY), CAMERA, xy=(5.0, 5.0), agl_m=AGL, **ATTITUDE)
    assert got == {"applied": False, "why": "the frame reaches off the map"}


def test_a_featureless_map_is_not_registered(ortho):
    """Where the map holds no structure, the correlation has no peak: the
    frame is refused as one that does not register."""
    blank = MapOrtho.__new__(MapOrtho)
    blank.__dict__.update(ortho.__dict__, rgb=np.full((1200, 1600, 3), 128, np.uint8))
    got = blank.register(_frame(ortho, TRUE_XY), CAMERA, xy=TRUE_XY, agl_m=AGL, **ATTITUDE)
    assert got == {"applied": False, "response": 0.0,
                   "why": f"the frame does not register: response 0.00 under {RESPONSE_MIN}"}
