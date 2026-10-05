"""The gt_perfect arm differs from the headline by the perception tier alone,
refuses to load without the diagnostic ack, and seeds the perfect sensor
with class nouns only."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from worlds.bench import run_citynav as rc
from worlds.bench.adapter import CityRefObject
from worlds.bench.perception_adapter import citynav_to_gt_perfect_objects
from worlds.perception.synthetic import GTPerfectPerception

_REPO_ROOT = Path(__file__).resolve().parents[1]
HEADLINE = _REPO_ROOT / "configs" / "citynav.yaml"
GT = _REPO_ROOT / "configs" / "citynav_gtperfect.yaml"

#: The keys the two arms are allowed to disagree on.
TIER_KEYS = {"perception", "gt_perfect"}


def _resolved(path: Path) -> dict:
    return dataclasses.asdict(rc._load_config(str(path)))


def _cityref(id_, name, object_type, pos, contour=None, descriptions=()):
    return CityRefObject(
        map_name="birmingham_block_0", id=id_, name=name, object_type=object_type,
        position=pos, dimension=(1.0, 1.0, 1.0), contour=contour or [],
        descriptions=list(descriptions),
    )


def test_the_tier_is_the_only_difference(monkeypatch):
    monkeypatch.setenv(rc._GT_DIAGNOSTIC_ACK_ENV, "1")
    a, b = _resolved(HEADLINE), _resolved(GT)
    assert len(a) >= 20 and set(a) == set(b)
    assert {k for k in a if a[k] != b[k]} == TIER_KEYS
    assert a["perception"] == "sam" and b["perception"] == "gt_perfect"
    assert b["gt_perfect"] == {
        "color_table_path": "data/gt_color_table_inclusive.json",
        "mask_px": 768,
        "min_blob_px": 24,
    }


def test_the_arm_refuses_to_load_without_the_ack(monkeypatch):
    monkeypatch.delenv(rc._GT_DIAGNOSTIC_ACK_ENV, raising=False)
    with pytest.raises(RuntimeError, match=rc._GT_DIAGNOSTIC_ACK_ENV):
        rc._load_config(str(GT))
    rc._load_config(str(HEADLINE))  # the headline never needs it


def test_the_factory_builds_the_perfect_sensor_from_class_nouns(monkeypatch, tmp_path):
    monkeypatch.setenv(rc._GT_DIAGNOSTIC_ACK_ENV, "1")
    table = tmp_path / "colors.json"
    table.write_text('{"birmingham_block_0": {"4": {"color": "red", "color_conf": "1.000"}}}')
    cfg = rc._load_config(str(GT))
    cfg.gt_perfect["color_table_path"] = str(table)
    objs = [
        _cityref(1, "Old Hall", "Building", (10.0, 20.0, 0.0), descriptions=["the old hall"]),
        _cityref(4, "Red Car", "Car", (1.0, 2.0, 0.0), [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]),
    ]
    sensor = rc._make_perception(cfg, objs)
    assert isinstance(sensor, GTPerfectPerception)
    assert sensor.mask_px == 768 and sensor.min_blob_px == 24
    by_id = {o.id: o for o in sensor.objects}
    assert by_id[1].label == "building" and by_id[1].class_hint == "buildings"
    assert by_id[4].label == "car" and by_id[4].attributes == {"color": "red", "color_conf": "1.000"}
    assert by_id[1].attributes == {}
    # no catalogue identity reaches a seed
    for o in sensor.objects:
        assert "Old Hall" not in (o.label, o.class_hint) and "old hall" not in o.label


def test_seeds_read_type_position_contour_and_nothing_named():
    gts = citynav_to_gt_perfect_objects([
        _cityref(2, "Weird Thing", "UnknownCategory", (0.0, 0.0, 5.0)),
        _cityref(3, "", "TrafficRoad", (5.0, 6.0, 100.0)),
    ])
    assert gts[0].label == "unknowncategory" and gts[0].class_hint == "pois"
    assert gts[1].label == "road" and gts[1].class_hint == "roads"
    assert gts[1].world_xy == (5.0, 6.0) and gts[0].contour is None
