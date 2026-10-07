"""Inspect places what stands around an object, each way the model can ask.

``get_feature_context`` (the graph tool a Reasoner calls as Inspect) returns
an object's identity, its footprint relations and, for an oriented object,
its long axis (the two bearings across it, which an 'across from' reading
looks along, and its two ends in world metres). On request it adds
the objects within a radius, nearest first, capped and optionally of some
categories; the objects named by id or by name (a name resolves to the
largest object of that name within the radius), with the graph's relation
when there is one and the centroids' distance and direction when there is
not; the neighbours across the long axis, on each side; and every nearby object placed
in a frame of reference: a cardinal's, an object's it faces (named or by
id), or the object's own axis when nothing resolves.

Every row names its object under one key, ``neighbor``. The block is baked
by the bake's own builder, written and read back, and
read through the tool dispatch, as the Reasoner reads it. Larger row is
north; the warehouse is long east to west, a lot touches its north face, a
road runs south of it, a shed and a kiosk stand off its east and west ends,
and two houses share a name: a small one 32 m north, a large one 96 m
south-west.
"""

from __future__ import annotations

import json
import re

import pytest

from worlds.search.llm.tools import ToolContext, dispatch_tool
from worlds.search.llm.tools.inspect_feature import _MIN_AXIS_CONF
from worlds.search.llm.tools.schemas import TOOL_SCHEMAS
from worlds.sws.graph import build_object_graph, load_graph, save_graph

GRID = (80, 80)


def _block(r0: int, r1: int, c0: int, c1: int) -> list[list[int]]:
    return [[r, c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


FEATURES = {
    "buildings": [
        {"cells": _block(38, 42, 20, 59), "building": "warehouse", "name": "Long Shed Works"},
        {"cells": _block(38, 42, 62, 65), "building": "shed"},
        {"cells": _block(39, 41, 14, 17), "building": "kiosk"},
        {"cells": _block(55, 58, 38, 41), "building": "house", "name": "Oak House"},
        {"cells": _block(2, 9, 2, 9), "building": "house", "name": "Oak House"},
    ],
    "parking": [{"cells": _block(43, 50, 30, 45), "amenity": "parking"}],
    "roads": [{"cells": _block(30, 30, 5, 75), "highway": "residential", "name": "Mill Road"}],
}
WAREHOUSE, SHED, KIOSK, NEAR_OAK, FAR_OAK = (f"buildings_{i}" for i in range(5))


@pytest.fixture(scope="module")
def ctx(tmp_path_factory) -> ToolContext:
    stem = str(tmp_path_factory.mktemp("inspect") / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    return ToolContext(grid_shape=GRID, features=FEATURES, graph=load_graph(stem), cell_size_m=2.0,
                       tile_name="t::inspect-around")


def _inspect(ctx, **args) -> dict:
    return json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": WAREHOUSE, **args}))


def _ids(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(row["neighbor"] for row in rows))


def test_the_default_answer_is_the_object_its_relations_and_its_axis(ctx):
    out = _inspect(ctx)
    assert (out["name"], out["world_xy"]) == ("Long Shed Works", [81.0, 81.0])
    assert [(r["neighbor"], r["direction"]) for r in out["relations"]["adjacent"]] == [("parking_0", "north")]
    assert (out["long_axis_direction"], out["across_directions"]) == ("east-west", ["south", "north"])
    assert out["ends_xy"] == [[41.0, 77.0], [119.0, 77.0]]
    assert "proximity" not in out and "related" not in out and "frame_meta" not in out
    assert "error" in json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": "buildings_99"}))


def test_an_object_with_no_axis_reports_none_and_buckets_nothing_across_it(ctx):
    """A square house's PCA orientation carries no confidence: Inspect gives
    it no long axis, no sides and no ends, and nothing across it, as its own
    frame is underdetermined; an object as oriented as an intrinsic frame
    needs (``oriented_frame``'s bar) keeps its axis."""
    house = json.loads(dispatch_tool(ctx, "get_feature_context", {
        "feature_id": NEAR_OAK, "include_across_neighbors": True, "frame_facing": "the moon"}))
    assert house["orientation_confidence"] < 0.35
    axis_keys = {"long_axis_bearing", "long_axis_direction", "across_bearings", "across_directions", "ends_xy"}
    assert axis_keys.isdisjoint(house) and "across_neighbors" not in house
    assert house["frame_meta"]["frame_of_reference"] == "underdetermined"
    shed = json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": SHED}))
    assert shed["orientation_confidence"] >= 0.35 and axis_keys <= set(shed)


def test_find_and_inspect_serve_the_one_orientation_bar_the_code_holds(ctx):
    """An object is oriented at ``_MIN_AXIS_CONF``: Inspect gives it a long
    axis there, and Find's ``min_orientation_confidence`` at that bar keeps
    exactly those objects. Both served descriptions name that bar and no
    other."""
    bar = f"{_MIN_AXIS_CONF:g}"
    (find,) = [t for t in TOOL_SCHEMAS if t["name"] == "search_features"]
    (inspect,) = [t for t in TOOL_SCHEMAS if t["name"] == "get_feature_context"]
    served = find["input_schema"]["properties"]["min_orientation_confidence"]["description"]
    assert re.findall(r"\d\.\d+", served) == [bar]
    assert re.findall(r"\d\.\d+", inspect["description"]) == [bar]
    kept = {r["id"] for r in json.loads(dispatch_tool(ctx, "search_features", {"min_orientation_confidence": _MIN_AXIS_CONF}))}
    with_axis = {fid for fid in ctx.graph.nodes
                 if "long_axis_bearing" in json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": fid}))}
    assert kept == with_axis and set(ctx.graph.nodes) - kept


def test_within_a_radius_nearest_first_capped_and_by_category(ctx):
    near = _inspect(ctx, within_m=40, within_top_k=3)["proximity"]
    assert [(r["neighbor"], r["distance_m"], r["direction"]) for r in near] == [
        ("parking_0", 12.6, "north"), ("roads_0", 20.0, "south"), (NEAR_OAK, 32.0, "north")]
    assert _ids(_inspect(ctx, within_m=40, within_categories=["roads"])["proximity"]) == ["roads_0"]
    assert _inspect(ctx, within_m=40, within_top_k=0)["proximity"] == []


def test_related_by_id_or_by_name_within_the_radius(ctx):
    related = _inspect(ctx, related_to=["parking_0", "Oak House", "Mill Road", "nowhere"])["related"]
    assert (related["parking_0"]["relation"], related["parking_0"]["direction"]) == ("adjacent", "north")
    # Two houses share the name: within the default 200 m, the larger one.
    oak = related["Oak House"]
    assert (oak["neighbor"], oak["relation"], oak["distance_m"], oak["direction"]) == (
        FAR_OAK, None, 96.2, "southwest")
    assert (related["Mill Road"]["distance_m"], related["Mill Road"]["direction"]) == (20.0, "south")
    assert related["nowhere"] == {"error": "not found"}
    within_50 = _inspect(ctx, related_to=["Oak House"], related_to_radius_m=50)["related"]["Oak House"]
    assert (within_50["neighbor"], within_50["direction"]) == (NEAR_OAK, "north")


def test_the_neighbours_across_the_long_axis_on_each_side(ctx):
    sides = _inspect(ctx, include_across_neighbors=True)["across_neighbors"]
    # Each neighbour once: the lot both touches the warehouse and stands near it.
    assert [r["neighbor"] for r in sides["south"]] == ["roads_0", FAR_OAK]
    assert [r["neighbor"] for r in sides["north"]] == ["parking_0", NEAR_OAK]
    assert SHED not in _ids(sides["south"] + sides["north"])  # off an end, not across


def test_a_cardinal_frame_places_every_neighbour_ahead_or_aside(ctx):
    out = _inspect(ctx, frame_facing="north")
    assert out["frame_meta"]["frame_of_reference"] == "absolute"
    placed = {r["neighbor"]: (r["forward_m"], r["left_m"]) for r in out["frame_neighbors"]}
    assert placed["roads_0"] == (-20.0, 0.0) and placed[NEAR_OAK][0] == 32.0
    assert placed[KIOSK] == (0.0, 48.0) and placed[SHED] == (0.0, -48.0)
    assert [r["distance_m"] for r in out["frame_neighbors"]] == sorted(r["distance_m"] for r in out["frame_neighbors"])


def test_an_object_frame_faces_what_it_names_and_leaves_it_out(ctx):
    out = _inspect(ctx, frame_facing="Oak House")
    meta = out["frame_meta"]
    assert (meta["frame_of_reference"], meta["facing_ref"], meta["forward_bearing_deg"]) == (
        "relative", FAR_OAK, 225.0)
    placed = {r["neighbor"]: (r["forward_m"], r["left_m"]) for r in out["frame_neighbors"]}
    assert FAR_OAK not in placed and placed["roads_0"] == (14.1, 14.1)
    assert _inspect(ctx, frame_facing=FAR_OAK)["frame_meta"]["facing_ref"] == FAR_OAK


def test_a_facing_nothing_resolves_falls_back_to_the_objects_own_axis(ctx):
    meta = _inspect(ctx, frame_facing="the moon")["frame_meta"]
    assert (meta["frame_of_reference"], meta["frame_basis"], meta["facing_ref"]) == (
        "intrinsic", "anchor_principal_axis", None)
    assert meta["forward_bearing_deg"] in (90.0, 270.0)
    # As served: a facing that resolves to nothing falls back; an omitted one
    # folds nothing (the default answer carries no frame).
    (inspect,) = [t for t in TOOL_SCHEMAS if t["name"] == "get_feature_context"]
    served = inspect["input_schema"]["properties"]["frame_facing"]["description"]
    assert "A value that resolves to no feature and no cardinal uses the feature's own axis" in served
