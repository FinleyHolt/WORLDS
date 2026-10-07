"""An answer past the size cap names the keys the tool returns, and only those.

Past ``_DISPATCH_MAX_CHARS`` a Find or Inspect answer is replaced by a
summary whose ``schema_hint`` tells the model the shape it would have read.
The hint lists every key a Find row or an Inspect answer carries, on any
path (a text search, a relation, a radius, several anchors, the fuzzy
retry; every opt-in of Inspect), and nothing a row never carries. The block
is baked by the bake's own builder, written and read back, with one runtime
detection on it, a map feature the drone has read the colour of, and the
drone overhead.
"""

from __future__ import annotations

import json
import re
import uuid

import pytest

from tests.wire import map_object
from tests.conftest import run_tool
from worlds.search.llm.tools import ToolContext
from worlds.search.llm.tools import dispatch as dispatch_mod
from worlds.search.protocol import RobotPose
from worlds.sws.graph import build_object_graph, load_graph, save_graph
from worlds.sws.graph.mask_cache import attach_mask_cache
from worlds.sws.graph.runtime import upsert_prior_percept

GRID = (60, 60)


def _block(rows: range, cols: range) -> list[list[int]]:
    return [[r, c] for r in rows for c in cols]


FEATURES = {
    "parking": [{"cells": _block(range(20, 36), range(20, 36)), "amenity": "parking", "name": "Oak Lot"}],
    "buildings": [
        {"cells": _block(range(36, 42), range(24, 31)), "building": "yes", "name": "Oak House"},
        {"cells": _block(range(26, 30), range(26, 30)), "building": "kiosk", "name": "Elm Kiosk"},
        {"cells": _block(range(30, 38), range(30, 34)), "building": "shed", "name": "Ash Shed"},
    ],
    "roads": [{"cells": _block(range(19, 20), range(10, 56)), "highway": "residential", "name": "Oak Street"}],
}


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    graph = load_graph(stem)
    attach_mask_cache(graph, GRID)
    graph.nodes["detected_1"] = map_object(
        "detected_1", (24, 24), cls="car", half=1, provenance="detected", name="car",
        observation_count=2, confidence=0.8)
    graph.invalidate_proximity_index()
    return ToolContext(grid_shape=GRID, features=FEATURES, graph=graph, cell_size_m=2.0,
                       tile_name=f"t::{uuid.uuid4().hex}", robot_pose=RobotPose(x=50.0, y=50.0, z=120.0, yaw_deg=0.0))


def _keys(answer) -> set[str]:
    rows = answer if isinstance(answer, list) else [answer]
    return {k for row in rows for k in row if not k.startswith("_")}


def _hinted(ctx, monkeypatch, name: str, args: dict) -> set[str]:
    """The keys the truncation summary of ``name`` names for its rows."""
    monkeypatch.setattr(dispatch_mod, "_DISPATCH_MAX_CHARS", 10)
    summary = json.loads(run_tool(ctx, name, args))
    monkeypatch.undo()
    assert summary["truncated"] is True
    return set(re.search(r"\{([^}]*)\}", summary["schema_hint"]).group(1).split(", "))


def test_find_names_every_key_a_row_carries_and_no_other(ctx, monkeypatch):
    calls = [
        {"query": "oak"},
        {"provenance_filter": "runtime"},
        {"anchor_feature_id": "parking_0", "relation": "overlaps"},
        {"anchor_feature_id": "parking_0", "radius_m": 30.0},
        {"anchor_feature_id": ["parking_0", "roads_0"], "direction": "north"},
        {"query": "Oak Hause"},
    ]
    carried = set().union(*(_keys(json.loads(run_tool(ctx, "search_features", c))) for c in calls))
    assert {"score", "overlap_fraction", "observation_count", "distance_m_by_anchor"} <= carried
    assert "cardinal_direction" in carried and "direction" not in carried  # one key per direction
    assert _hinted(ctx, monkeypatch, "search_features", calls[0]) == carried


def test_inspect_names_every_key_its_answer_carries_and_no_other(ctx, monkeypatch):
    upsert_prior_percept(ctx.graph, "roads_0", {"color": "gray 0.90", "color_conf": "0.900"}, px=100)
    args = {"feature_id": "roads_0", "within_m": 40, "related_to": ["Oak House"],
            "include_across_neighbors": True, "frame_facing": "north"}
    carried = _keys(json.loads(run_tool(ctx, "get_feature_context", args)))
    assert {"world_xy", "cells_extent_m", "provenance_state", "from_drone", "across_neighbors",
            "color"} <= carried
    assert _hinted(ctx, monkeypatch, "get_feature_context", args) == carried
