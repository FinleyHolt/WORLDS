"""A recorded frame is posed through the sortie's calibration as the station posed it.

The station hands the harness each camera frame turned north-up, at the
camera's position (the fix plus the solve's GNSS bias) and height, with the
ground corners the turned canvas meets under the solved boresight and the
airframe's roll and pitch. The expected values below are that chain's own
output for the same fix, attitude and synthetic ``boresight.json`` (lever
arm and per-frame registration aside, which the replay does not carry).
Vacuity floor: a level frame with no calibration is the level footprint
``live_observation`` sizes from the sensor.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from benchmarks.flight.recording import Boresight, posed_frame
from worlds.perception.observation import frame_corners_xy

SYNTHETIC = {
    "sensor": {"hfov_deg": 92.0, "vfov_deg": 76.0, "mount_pitch_deg": 84.0, "mount_roll_deg": 3.0,
               "world_yaw_deg": 0.0},
    "nav_chain": {"gnss_bias_e_m": -1.5, "gnss_bias_n_m": 2.5},
}

# (frame w, h, fix x, y, MSL, ground, heading, roll, pitch) -> (pose, canvas h, w, corners [TL, TR, BR, BL])
STATION = [
    ((64, 48, 1265.0, 1220.0, 50.0, 10.0, 30.0, -6.0, 4.0),
     ((1263.5, 1222.5, 50.0), (74, 80),
      [(1212.5122, 1276.8626), (1333.5011, 1290.2283), (1316.1867, 1181.0747), (1224.3546, 1187.402)])),
    ((1024, 768, 100.0, -40.0, 95.0, 34.85, 0.0, 2.0, -9.0),
     ((98.5, -37.5, 95.0), (768, 1024),
      [(27.6627, 9.2461), (149.0934, 0.9059), (152.7496, -85.9166), (20.5356, -94.7649)])),
    ((1024, 768, 0.0, 0.0, 60.0, 0.0, 247.5, 0.0, 0.0),
     ((-1.5, 2.5, 60.0), (1240, 1102),
      [(-87.9185, 103.9336), (68.0792, 91.0825), (51.9029, -55.7756), (-67.3712, -62.1439)])),
]


@pytest.fixture
def boresight(tmp_path) -> Boresight:
    path = tmp_path / "boresight.json"
    path.write_text(json.dumps(SYNTHETIC))
    return Boresight.load(path)


@pytest.mark.parametrize(("given", "station"), STATION)
def test_the_pose_and_corners_are_the_stations(boresight, given, station):
    w, h, x, y, msl, ground, heading, roll, pitch = given
    (sx, sy, sz), canvas, corners = station
    rgb, pose, served = posed_frame(np.zeros((h, w, 3), np.uint8), x=x, y=y, msl=msl, ground_z=ground,
                                    heading_deg=heading, roll_deg=roll, pitch_deg=pitch, boresight=boresight)
    assert pose == pytest.approx({"x": sx, "y": sy, "z": sz, "heading_deg": 0.0}, abs=1e-6)
    assert rgb.shape[:2] == canvas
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
