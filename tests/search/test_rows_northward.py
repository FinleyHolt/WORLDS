"""The grid compass follows the bake's row direction.

The image convention reads a larger row as south; a bake whose rows grow
with northing (``tiles/roble_v1``) sets ``SEARCH_ROWS_NORTHWARD=1`` and
reads it as north. Vacuity floor: the two readings disagree on the same
pair, and the Stanford pair is the one the map settles (Cagan Stadium is
north of Sunken Diamond).
"""

from __future__ import annotations

import numpy as np
import pytest

from worlds.search.llm.tools import geometry
from worlds.sws import spatial

DIAMOND_RC = (208.0, 416.7)  # leisure_156 in tiles/roble_v1
CAGAN_RC = (284.4, 446.8)  # leisure_150


def test_image_rows_read_a_larger_row_as_south(monkeypatch):
    monkeypatch.delenv("SEARCH_ROWS_NORTHWARD", raising=False)
    assert spatial.cardinal_direction(*DIAMOND_RC, *CAGAN_RC) == "south"
    assert 150.0 < spatial._compass_bearing_deg(DIAMOND_RC, CAGAN_RC) < 170.0
    assert geometry._centroid_bearing_deg(DIAMOND_RC, CAGAN_RC) == pytest.approx(
        spatial._compass_bearing_deg(DIAMOND_RC, CAGAN_RC), abs=0.1)


def test_northward_rows_put_cagan_north_of_the_diamond(monkeypatch):
    monkeypatch.setenv("SEARCH_ROWS_NORTHWARD", "1")
    assert spatial.cardinal_direction(*DIAMOND_RC, *CAGAN_RC) == "north"
    assert spatial.cardinal_direction(*DIAMOND_RC, *CAGAN_RC, n_ways=8) == "north"
    bearing = spatial._compass_bearing_deg(DIAMOND_RC, CAGAN_RC)
    assert 10.0 < bearing < 35.0
    assert geometry._centroid_bearing_deg(DIAMOND_RC, CAGAN_RC) == pytest.approx(bearing, abs=0.1)
    # East-west is untouched by the row direction.
    assert spatial.cardinal_direction(100.0, 100.0, 100.0, 160.0) == "east"


def test_orientation_mirrors_with_the_row_direction(monkeypatch):
    rows = np.array([0, 1, 2, 3, 4], dtype=float)
    cols = np.array([0, 1, 2, 3, 4], dtype=float)
    monkeypatch.delenv("SEARCH_ROWS_NORTHWARD", raising=False)
    image_deg, _ = spatial.compute_orientation(rows, cols)
    monkeypatch.setenv("SEARCH_ROWS_NORTHWARD", "1")
    north_deg, _ = spatial.compute_orientation(rows, cols)
    assert image_deg == pytest.approx(135.0, abs=0.5) and north_deg == pytest.approx(45.0, abs=0.5)
