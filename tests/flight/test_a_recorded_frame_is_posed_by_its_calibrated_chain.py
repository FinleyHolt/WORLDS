"""A recorded frame is posed through the sortie's calibration, and every
pixel lands where the camera saw it.

The harness takes each camera frame as the camera took it, at the camera's
position (the fix plus the solve's GNSS bias), height and bearing, with
the ground corners its corner pixels meet under the solved boresight and
the airframe's roll and pitch, and rectifies it north-up by the
perspective those corners give. At heading 0 the expected values are the
station's chain's own output for the same fix, attitude and synthetic
``boresight.json`` (lever arm and per-frame registration aside, which the
replay does not carry); at any heading a marked pixel is projected where
the chain casts its ray. Vacuity floor: a level frame with no calibration
is the level footprint ``live_observation`` sizes from the sensor.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from benchmarks.flight.recording import Boresight, camera_to_enu, posed_frame
from worlds.perception.frame_observation import live_observation
from worlds.perception.geolocate import TileFrame, frame_px_to_world
from worlds.perception.observation import frame_corners_xy
from worlds.perception.sensor_spec import resolve_sensor

SYNTHETIC = {
    "sensor": {"hfov_deg": 92.0, "vfov_deg": 76.0, "mount_pitch_deg": 84.0, "mount_roll_deg": 3.0,
               "world_yaw_deg": 0.0},
    "nav_chain": {"gnss_bias_e_m": -1.5, "gnss_bias_n_m": 2.5},
}

# (frame w, h, fix x, y, MSL, ground, heading, roll, pitch) -> (pose, corners [TL, TR, BR, BL])
STATION = ((1024, 768, 100.0, -40.0, 95.0, 34.85, 0.0, 2.0, -9.0),
           ((98.5, -37.5, 95.0),
            [(27.6627, 9.2461), (149.0934, 0.9059), (152.7496, -85.9166), (20.5356, -94.7649)]))


@pytest.fixture
def boresight(tmp_path) -> Boresight:
    path = tmp_path / "boresight.json"
    path.write_text(json.dumps(SYNTHETIC))
    return Boresight.load(path)


def test_a_frame_at_heading_0_is_posed_as_the_station_posed_it(boresight):
    (w, h, x, y, msl, ground, heading, roll, pitch), ((sx, sy, sz), corners) = STATION
    rgb = np.zeros((h, w, 3), np.uint8)
    raw, pose, served = posed_frame(rgb, x=x, y=y, msl=msl, ground_z=ground, heading_deg=heading,
                                    roll_deg=roll, pitch_deg=pitch, boresight=boresight)
    assert pose == pytest.approx({"x": sx, "y": sy, "z": sz, "heading_deg": 0.0}, abs=1e-6)
    assert raw.shape == rgb.shape
    assert np.allclose(served, corners, atol=1e-3)


def test_a_level_frame_without_calibration_is_the_level_footprint(tmp_path):
    path = tmp_path / "datasheet.json"
    path.write_text(json.dumps({"sensor": {"hfov_deg": 90.0, "vfov_deg": 73.7398, "mount_pitch_deg": 90.0},
                                "nav_chain": {}}))
    _rgb, _pose, served = posed_frame(np.zeros((768, 1024, 3), np.uint8), x=5.0, y=7.0, msl=70.0, ground_z=10.0,
                                      heading_deg=0.0, roll_deg=0.0, pitch_deg=0.0, boresight=Boresight.load(path))
    # Corner pixel centres, half a pixel in from the frame's edge.
    half_across = 60.0 * math.tan(math.radians(45.0)) * (1 - 1 / 1024)
    half_along = 60.0 * math.tan(math.radians(73.7398 / 2)) * (1 - 1 / 768)
    level = frame_corners_xy((5.0, 7.0), half_across_m=half_across, half_along_m=half_along, yaw_deg=0.0)
    assert np.allclose(served, level, atol=1e-6)


# A camera 9.3 degrees off nadir, as the sortie's solve put it.
TILTED = {"sensor": {"hfov_deg": 92.0, "vfov_deg": 76.0, "mount_pitch_deg": 80.7, "mount_roll_deg": 1.0},
          "nav_chain": {"gnss_bias_e_m": -1.5, "gnss_bias_n_m": 2.5}}
PIXELS = [(384, 512), (60, 80), (60, 940), (700, 940), (700, 80), (200, 650)]


@pytest.mark.parametrize("heading", [0.0, 90.0, 180.0, 348.0])
@pytest.mark.parametrize(("roll", "pitch"), [(0.0, 0.0), (-6.8, 4.3)])
def test_every_pixel_lands_where_the_camera_saw_it(tmp_path, heading, roll, pitch):
    """A pixel of the posed frame, read through the observation the harness
    builds from it, lands on the ground where the calibrated chain casts
    that pixel's ray, at every heading. Vacuity floor: every marked pixel
    survives onto the observation."""
    path = tmp_path / "boresight.json"
    path.write_text(json.dumps(TILTED))
    b = Boresight.load(path)
    w, h, agl = 1024, 768, 53.0
    fx = w / (2.0 * math.tan(math.radians(b.hfov_deg) / 2.0))
    fy = h / (2.0 * math.tan(math.radians(b.vfov_deg) / 2.0))
    rot = camera_to_enu(b, heading_deg=heading, roll_deg=roll, pitch_deg=-pitch)
    for row, col in PIXELS:
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[row - 2:row + 3, col - 2:col + 3] = 255
        raw, pose, corners = posed_frame(rgb, x=300.0, y=200.0, msl=agl, ground_z=0.0, heading_deg=heading,
                                         roll_deg=roll, pitch_deg=pitch, boresight=b)
        obs = live_observation(raw, pose_xy=(pose["x"], pose["y"]), altitude_m=pose["z"], yaw_deg=pose["heading_deg"],
                               sensor=resolve_sensor("archer_imx290_nadir"), ground_z_m=0.0,
                               tile=TileFrame(0.0, 0.0, 2.0, (400, 400)), corners_xy=corners)
        weight = obs.rgb[..., 0].astype(np.float64)
        assert weight.sum() > 0, (row, col)
        rr, cc = np.mgrid[0:weight.shape[0], 0:weight.shape[1]]
        got = frame_px_to_world(np.array([(rr * weight).sum() / weight.sum()]),
                                np.array([(cc * weight).sum() / weight.sum()]), weight.shape,
                                obs.ortho_view_corners_xy)
        e, n, up = rot @ np.array([(col + 0.5 - w / 2) / fx, (row + 0.5 - h / 2) / fy, 1.0])
        cast = (pose["x"] + agl / -up * e, pose["y"] + agl / -up * n)
        assert math.dist((got[0][0], got[1][0]), cast) < 0.5, (row, col, (got[0][0], got[1][0]), cast)


def test_the_observation_is_north_up_and_dark_where_the_camera_did_not_look(tmp_path):
    """The served frame is rectified onto a north-up canvas over its
    footprint's bounding box; the canvas the footprint does not cover
    carries zero depth. ``world_yaw_deg`` turns the frame as a heading does."""
    path = tmp_path / "boresight.json"
    path.write_text(json.dumps({**TILTED, "sensor": {**TILTED["sensor"], "world_yaw_deg": 30.0}}))
    raw, pose, corners = posed_frame(np.full((48, 64, 3), 200, np.uint8), x=0.0, y=0.0, msl=60.0, ground_z=0.0,
                                     heading_deg=0.0, roll_deg=0.0, pitch_deg=0.0, boresight=Boresight.load(path))
    assert raw.shape == (48, 64, 3) and pose["heading_deg"] == pytest.approx(30.0)
    obs = live_observation(raw, pose_xy=(pose["x"], pose["y"]), altitude_m=60.0, yaw_deg=pose["heading_deg"],
                           sensor=resolve_sensor("archer_imx290_nadir"), ground_z_m=0.0,
                           tile=TileFrame(-200.0, -200.0, 2.0, (200, 200)), corners_xy=corners)
    fl, fr, br, bl = obs.ortho_view_corners_xy
    assert fl[1] == fr[1] and bl[1] == br[1] and fl[0] == bl[0] and fr[0] == br[0]
    assert fl[0] == pytest.approx(min(c[0] for c in corners)) and fl[1] == pytest.approx(max(c[1] for c in corners))
    assert float(obs.depth.max()) == pytest.approx(60.0) and float(obs.depth.min()) == 0.0
    assert obs.depth.shape == obs.rgb.shape[:2]
