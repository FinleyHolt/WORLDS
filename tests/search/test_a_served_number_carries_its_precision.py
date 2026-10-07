"""A number a tool serves carries the precision it is meant to, and no noise.

The bake stores an edge's distance and overlap as float32, so a relation row
read back would serve ``18.399999618530273`` for 18.4 m. Every Find and
Inspect answer is rounded as it is rendered for the model: metres and
degrees to one decimal, a world position to two, a fuzzy score to two, a
fraction or a confidence to three. The tools rank and sort before the
render, at full precision, and the render never reorders a row. The block
is baked by the bake's own builder, written and read back, with one runtime
detection on it and the drone overhead.
"""

from __future__ import annotations

import json
import uuid

import pytest

from tests.wire import map_object
from tests.conftest import run_tool
from worlds.search.llm.tools import ToolContext
from worlds.search.llm.tools.dispatch import tool_answer
from worlds.search.protocol import RobotPose
from worlds.sws.graph import build_object_graph, load_graph, save_graph
from worlds.sws.graph.mask_cache import attach_mask_cache

GRID = (60, 60)

#: The decimals a served number carries, by its key; any other, metres and
#: degrees, carries one.
DECIMALS = {"overlap_fraction": 3, "orientation_confidence": 3, "axis_confidence": 3,
            "confidence": 3, "score": 2, "world_xy": 2}


def _block(r0: int, r1: int, c0: int, c1: int) -> list[list[int]]:
    return [[r, c] for r in range(r0, r1) for c in range(c0, c1)]


FEATURES = {
    "parking": [{"cells": _block(20, 36, 20, 36), "amenity": "parking", "name": "Oak Lot"}],
    "buildings": [
        {"cells": _block(36, 41, 23, 30), "building": "yes", "name": "Oak House"},
        {"cells": _block(31, 39, 33, 40), "building": "shed", "name": "Ash Shed"},
        {"cells": _block(26, 29, 26, 31), "building": "kiosk", "name": "Elm Kiosk"},
    ],
    "roads": [{"cells": _block(19, 20, 10, 56), "highway": "residential", "name": "Oak Street"}],
}

CALLS = [
    ("search_features", {"anchor_feature_id": "parking_0", "relation": "adjacent"}),
    ("search_features", {"anchor_feature_id": "parking_0", "radius_m": 40.0, "direction": "north"}),
    ("search_features", {"anchor_feature_id": ["parking_0", "roads_0"], "radius_m": 60.0}),
    ("search_features", {"provenance_filter": "runtime"}),
    ("search_features", {"query": "Oak Street zzz"}),
    ("get_feature_context", {"feature_id": "parking_0", "within_m": 40, "related_to": ["Ash Shed"],
                             "include_across_neighbors": True, "frame_facing": "north"}),
    ("get_feature_context", {"feature_id": "roads_0", "frame_facing": "Oak House"}),
]


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    graph = load_graph(stem)
    attach_mask_cache(graph, GRID)
    graph.nodes["detected_1"] = map_object(
        "detected_1", (24, 24), cls="car", half=1, provenance="detected", name="car",
        observation_count=2, confidence=0.8123)
    graph.invalidate_proximity_index()
    return ToolContext(grid_shape=GRID, features=FEATURES, graph=graph, cell_size_m=2.0,
                       tile_name=f"t::{uuid.uuid4().hex}", robot_pose=RobotPose(x=50.0, y=50.0, z=120.0, yaw_deg=0.0))


def _floats(value, key=None):
    """Every ``(key, float)`` in an answer, a list's numbers under its key."""
    if isinstance(value, float):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _floats(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _floats(v, key)


def _decimals(x: float) -> int:
    return len(repr(x).split(".")[1]) if "." in repr(x) else 0


def test_every_served_number_carries_its_precision_and_no_more(ctx):
    raw = [tool_answer(ctx, name, args) for name, args in CALLS]
    # Vacuity floor: the raw answers carry the float32 noise and a full-precision score.
    noisy = {k for answer in raw for k, x in _floats(answer) if _decimals(x) > DECIMALS.get(k, 1)}
    assert {"distance_m", "overlap_fraction", "score"} <= noisy
    for (name, args), before in zip(CALLS, raw):
        served = json.loads(run_tool(ctx, name, args))
        over = [(k, x) for k, x in _floats(served) if _decimals(x) > DECIMALS.get(k, 1)]
        assert over == [], (name, args)
        if isinstance(served, list):  # the render keeps the tool's ranking
            assert [r.get("id") for r in served] == [r.get("id") for r in before]
    rows = {r["name"]: r for r in json.loads(run_tool(ctx, *CALLS[0]))}
    assert (rows["Oak Street"]["distance_m"], rows["Ash Shed"]["overlap_fraction"]) == (19.7, 0.268)
