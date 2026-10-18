"""The replay serves the frame that looked nearest the stop, as the station's ring rule asks where a frame looked.

The camera is mounted ten degrees off nadir, forward, and flies north 40 m
up: each frame looks about 7 m ahead of the camera. The frame served at a
stop is the one whose image centre met the ground nearest it, not the one
whose camera was over it, and ``offset_m`` is how far from the stop that
centre met the ground. Vacuity floor: the camera nearest the stop is four
frames later.
"""

from __future__ import annotations

import math

import pytest

from benchmarks.flight.recording import Boresight, Recording
from benchmarks.flight.registration import MapOrtho
from tests.flight.test_a_recorded_sortie_is_replayed import _write_sortie
from tests.flight.test_a_replayed_frame_is_registered import AGL, BLANK, MAP, block  # noqa: F401 (the fixture)

CAMERA = Boresight(hfov_deg=90.0, vfov_deg=73.7398, mount_pitch_deg=80.0, gnss_bias_e_m=1.0, gnss_bias_n_m=-0.5)
TRACK = [(200.0, 100.0 + 2.0 * i) for i in range(16)]
STOP = (201.0, 119.5)  # over the camera of frame 10, after the bias


def test_the_frame_whose_centre_met_the_ground_nearest_the_stop_is_served(block):  # noqa: F811
    _write_sortie(block / "sensors.mcap", TRACK, [BLANK] * len(TRACK), msl=AGL)
    rec = Recording(block / "sensors.mcap", MAP, CAMERA, MapOrtho(block / "ortho.png", MAP))
    _rgb, pose, seen = rec.nearest(STOP)
    ahead = AGL / math.tan(math.radians(CAMERA.mount_pitch_deg))
    assert seen["seq"] == 6 and (pose["x"], pose["y"]) == pytest.approx((201.0, 111.5))
    assert seen["look_xy"] == pytest.approx([201.0, 111.5 + ahead])
    assert seen["offset_m"] == pytest.approx(abs(111.5 + ahead - STOP[1]), abs=0.01)


def test_a_stop_a_frame_covers_is_imaged_though_every_centre_looked_past_the_ring(block):  # noqa: F811
    """A stop 30 m abeam of the track lies inside the 90-degree frames' footprints
    though every image centre met the ground at least 30 m from it: it is served
    (``covers``), and a stop 80 m abeam, outside every footprint, is not."""
    _write_sortie(block / "sensors.mcap", TRACK, [BLANK] * len(TRACK), msl=AGL)
    rec = Recording(block / "sensors.mcap", MAP, CAMERA, MapOrtho(block / "ortho.png", MAP))
    _rgb, _pose, seen = rec.nearest((231.0, 119.5))
    assert seen["covers"] and seen["offset_m"] >= 30.0
    _rgb, _pose, seen = rec.nearest((281.0, 119.5))
    assert not seen["covers"]
