"""The perfect sensor's mask round-trips through the ortho projector to the
GT cells, sees the whole view square and nothing outside it, and never reads
the instruction."""
from __future__ import annotations

import math

import numpy as np

from worlds.perception.geolocate import TileFrame, project_mask_to_tile_cells_ortho
from worlds.perception.observation import Observation, view_square_corners_xy
from worlds.perception.synthetic import GTObject, GTPerfectPerception


def _obs(pose_xy=(500.0, 500.0), half_m=100.0):
    corners = view_square_corners_xy(pose_xy, half_m, 0.0)
    xs = [float(c[0]) for c in corners]
    ys = [float(c[1]) for c in corners]
    return Observation(
        pose_xy=pose_xy, altitude_m=half_m, yaw_deg=0.0,
        semantic=np.zeros((4, 4), dtype=np.int32), height=None, fov_m=0.0,
        world_window=(min(xs), min(ys), max(xs), max(ys)),
        ortho_view_corners_xy=corners,
    )


def _square(cx, cy, r=2.0):
    return [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]


def _obj(oid, cx, cy, contour=None, **kw):
    return GTObject(
        world_xy=(cx, cy), label="car", class_hint="pois", object_type="Car",
        id=oid, contour=contour, **kw,
    )


def test_the_footprint_round_trips_to_the_gt_cells_and_only_in_crop_objects_show():
    sensor = GTPerfectPerception(objects=[
        _obj(1, 530.0, 470.0, _square(530.0, 470.0)),   # in the square
        _obj(2, 599.0, 401.0, _square(599.0, 401.0)),   # a corner
        _obj(3, 700.0, 500.0, _square(700.0, 500.0)),   # outside
    ])
    obs = _obs()
    dets = sensor.detect(obs, obs.pose_xy, instruction_hint="the red car")
    assert [d.metadata["source_id"] for d in dets] == [1, 2]
    tile = TileFrame(x_min=0.0, y_min=0.0, cell_size_m=2.0, grid_shape=(500, 500))
    for d in dets:
        tp = project_mask_to_tile_cells_ortho(
            d.mask, view_corners_xy=obs.ortho_view_corners_xy, tile=tile
        )
        assert tp is not None
        assert math.hypot(tp.centroid_xy[0] - d.world_xy[0], tp.centroid_xy[1] - d.world_xy[1]) < 2.0
        assert d.label == "car" and d.confidence == 1.0 and d.source_tier == "gt_perfect"


def test_a_tiny_or_missing_contour_still_clears_the_projector_floor():
    sensor = GTPerfectPerception(objects=[_obj(1, 500.0, 500.0, None)], min_blob_px=24)
    dets = sensor.detect(_obs(), (500.0, 500.0))
    assert len(dets) == 1 and dets[0].mask.to_full().sum() >= 24


def test_the_instruction_changes_nothing_and_the_colour_row_rides():
    row = {"color": "white", "color_conf": "1.000"}
    sensor = GTPerfectPerception(objects=[_obj(1, 500.0, 500.0, _square(500.0, 500.0), attributes=row)])
    obs = _obs()
    a = sensor.detect(obs, obs.pose_xy, instruction_hint=None)
    b = sensor.detect(obs, obs.pose_xy, instruction_hint="the white car by the gate")
    assert [d.world_xy for d in a] == [d.world_xy for d in b]
    assert a[0].attributes == row
    assert "world_contour" not in a[0].metadata  # no dimension: no tightness gate pass


def test_the_world_contour_is_gated_on_tightness():
    tight = _obj(1, 500.0, 500.0, _square(500.0, 500.0, 2.0), dimension=(4.0, 4.0, 1.5))
    loose = _obj(2, 520.0, 500.0, _square(520.0, 500.0, 6.0), dimension=(4.0, 4.0, 1.5))
    dets = GTPerfectPerception(objects=[tight, loose]).detect(_obs(), (500.0, 500.0))
    assert "world_contour" in dets[0].metadata
    assert dets[0].metadata["world_contour"][0] == dets[0].metadata["world_contour"][-1]
    assert "world_contour" not in dets[1].metadata
