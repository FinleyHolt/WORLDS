"""The replay registers the frame it serves on the map's ortho, as the station did.

A sortie over a synthetic block whose every frame is the ortho as the camera
saw it from a position the fixes miss by a known offset: the served frame
is registered back onto that position (``measured``). A served frame the
map does not hold (a blank one, no edge to correlate) is refused by the
station's reason and takes the shift of the registered frame nearest it in
time (``nearest``), the station's rule for a frame its matcher refused;
with no registered frame near it, it stands at the calibrated chain's pose. Vacuity floor: the offset is
metres, and the chain's own pose misses by all of it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from benchmarks.flight.recording import Boresight, Recording, ground_corners
from benchmarks.flight.registration import MapOrtho
from tests.flight.test_a_frame_is_registered_on_the_map import _texture
from tests.flight.test_a_recorded_sortie_is_replayed import EPSG, ORIGIN, _write_sortie

MAP = "synthetic_block"
CAMERA = Boresight(hfov_deg=90.0, vfov_deg=73.7398, gnss_bias_e_m=1.0, gnss_bias_n_m=-0.5)
AGL = 40.0
MISS = (2.0, -3.0)  # where the camera truly was, from the biased fix
TRACK = [(180.0 + 2.0 * i, 150.0) for i in range(11)]  # the stop is over the sixth fix
BLANK = np.full((384, 512, 3), 128, np.uint8)
STOP = (TRACK[5][0] + CAMERA.gnss_bias_e_m, TRACK[5][1] + CAMERA.gnss_bias_n_m)


@pytest.fixture
def block(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path))
    (tmp_path / f"{MAP}_meta.json").write_text(json.dumps({
        "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 400.0, "y_max": 300.0},
        "georef": {"crs_utm_epsg": EPSG, "origin_e": ORIGIN[0], "origin_n": ORIGIN[1]}}))
    Image.fromarray(_texture(1, (1200, 1600))).save(tmp_path / "ortho.png")
    return tmp_path


def _taken(ortho: MapOrtho, x: float, y: float) -> np.ndarray:
    """The 512 x 384 nadir frame the camera takes from the biased fix ``(x, y)`` moved by :data:`MISS`."""
    xy = (x + CAMERA.gnss_bias_e_m + MISS[0], y + CAMERA.gnss_bias_n_m + MISS[1])
    return ortho.view(ground_corners(512, 384, 256.0, 256.0, CAMERA, xy=xy, agl_m=AGL, heading_deg=0.0,
                                     roll_deg=0.0, pitch_deg=0.0), 512, 384)


def _served(block, frames) -> tuple[dict, dict]:
    _write_sortie(block / "sensors.mcap", TRACK, frames, msl=AGL)
    ortho = MapOrtho(block / "ortho.png", MAP)
    _rgb, pose, seen = Recording(block / "sensors.mcap", MAP, CAMERA, ortho).nearest(STOP)
    assert seen["seq"] == 5
    return pose, seen


def test_the_served_frame_is_registered_onto_where_the_camera_was(block):
    ortho = MapOrtho(block / "ortho.png", MAP)
    pose, seen = _served(block, [_taken(ortho, x, y) for x, y in TRACK])
    assert seen["registration"]["applied"] and seen["registration"]["source"] == "measured"
    assert (pose["x"], pose["y"]) == pytest.approx((STOP[0] + MISS[0], STOP[1] + MISS[1]), abs=0.5)


def test_a_refused_frame_takes_the_nearest_registered_frames_shift(block):
    ortho = MapOrtho(block / "ortho.png", MAP)
    frames = [_taken(ortho, x, y) for x, y in TRACK]
    for i in (4, 5, 6, 7):  # the stop's frame and three around it; the nearest that registers is two seconds off
        frames[i] = BLANK
    pose, seen = _served(block, frames)
    reg = seen["registration"]
    assert reg["applied"] and reg["source"] == "nearest" and reg["nearest_seq"] == 3 and reg["nearest_s"] == 2.0
    # The refusal is the frame's own measurement, kept apart from the shift it took.
    assert "why" not in reg and "response" not in reg
    assert reg["measured"]["why"].startswith("the frame does not register: response")
    assert (pose["x"], pose["y"]) == pytest.approx((STOP[0] + MISS[0], STOP[1] + MISS[1]), abs=0.5)


def test_with_no_registered_frame_near_it_the_frame_stands_on_the_chain(block):
    pose, seen = _served(block, [BLANK] * len(TRACK))
    assert not seen["registration"]["applied"] and "source" not in seen["registration"]
    assert (pose["x"], pose["y"]) == pytest.approx(STOP, abs=1e-6)
