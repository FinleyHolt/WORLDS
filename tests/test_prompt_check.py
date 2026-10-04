"""The prompt check reads the Stanford bake the way the Find tool does.

Vacuity floor: on the bake shipped in ``tiles/stanford_v1``, a Barnes
Court instruction reports the shared name and the lot's twins, and the
Memorial Way row reports one amphitheatre and no parking twin of size.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from benchmarks.flight import prompt_check

TILES = Path(__file__).resolve().parents[1] / "tiles" / "stanford_v1"
pytestmark = pytest.mark.skipif(not (TILES / "stanford_block_0_features.json").exists(), reason="no stanford_v1 bake")


@pytest.fixture(scope="module")
def features():
    return prompt_check.load_features("stanford_block_0", TILES)


def test_a_shared_name_and_the_lots_twins_are_reported(features, monkeypatch):
    monkeypatch.setenv("SEARCH_ROWS_NORTHWARD", "1")
    r = prompt_check.check("the small parking lot off Barnes Court by the bus stop", features, (1423.0, 99.0), twin_radius_m=120.0)
    barnes = next(a for a in r["anchors"] if a["name"] == "barnes court")
    assert barnes["n"] >= 3
    assert r["target"]["fid"] == "parking_21"
    twins = {t["fid"]: t for t in r["twins"]}
    assert "parking_20" in twins and twins["parking_20"]["dist_m"] < 40
    assert "parking_22" in twins  # the long lot the name pulls toward
    assert "bus stop" not in {a["name"] for a in r["anchors"]}  # not a name; the POI is "Olmsted Road & Barnes Court"


def test_memorial_way_has_one_amphitheatre_and_no_twin_of_size(features, monkeypatch):
    monkeypatch.setenv("SEARCH_ROWS_NORTHWARD", "1")
    r = prompt_check.check("Fly to Memorial Way, the block just south of Frost Amphitheatre between Lasuen Mall and Galvez Street: "
                           "the parking bays along the street between the Memorial Way District Work building and Memorial Hall.",
                           features, (205.0, 185.0))
    frost = next(a for a in r["anchors"] if a["name"] == "frost amphitheatre")
    assert frost["n"] == 1
    assert r["target"]["fid"] == "parking_16"
    assert all(t["cells"] < 20 for t in r["twins"]), r["twins"]
    assert "south" in r["compass_words"]
    frost_line = next(c for c in r["compass"] if c["anchor"] == "frost amphitheatre")
    assert frost_line["target_is"].startswith("south")
    assert "baseball" in {a["name"] for a in prompt_check.check("the baseball diamond", features, None)["anchors"]}
    text = prompt_check.render(r)
    assert "frost amphitheatre" in text and "parking_16" in text
