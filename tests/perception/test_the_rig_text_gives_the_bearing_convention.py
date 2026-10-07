"""Served text gives bearings as raw degrees ("30 m at 291 deg from the
stop", ``bearing_deg``); the rig text every Reasoner reads says which way
they turn."""

import pytest

from worlds.perception.sensor_spec import list_sensors, resolve_sensor


@pytest.mark.parametrize("name", list_sensors())
def test_every_rig_text_says_bearings_turn_clockwise_from_north(name):
    assert "Bearings are degrees clockwise from north" in resolve_sensor(name).description
