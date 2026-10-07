"""Every direction a model reads puts a larger row further north.

Every bake's rows grow with northing (``row = (y - y_min) / cell``, as
``worlds/perception/geolocate.py`` places a mask and every reader places a
centroid in the world), and the frames the models read are north-up. So the
compass has one convention: a larger row is further north, a larger column
further east. Here a real graph is built by the bake's own builder from a
tiny prior: building B sits due north of building A (five rows larger),
touching it; building S sits due south, apart; a road runs north-east. Every
path that turns a row/column offset or a world offset into a direction names
B north of A: the baked edge and the runtime upsert's edge, ``proximity``,
Find's direction filter (by edge and by centroid), Inspect's relations,
``related``, frames and place from the drone (north-up whichever way the
drone faces), the stop packet's bearing, the Judge's neighbours
block and the sweep's spatial check. Vacuity floor: every check also names
the opposite answer for the opposite object (S south, a "south of" claim
scored a miss), so a compass mirrored north-south fails each one.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.llm.tools import ToolContext
from worlds.search.llm.tools.find import search_features
from worlds.search.llm.tools.inspect_feature import get_feature_context
from worlds.search.loop_state import StopPerception
from worlds.search.reasoning.neighbours_block import build_runtime_neighbours_block
from worlds.search.reasoning.cross_pollinate import cross_pollinate_evidence
from worlds.search.reasoning.packets import _render_detections_in_view_block
from worlds.search.stop_round import detections_in_view
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import (
    attach_mask_cache,
    build_object_graph,
    load_graph,
    save_graph,
    upsert_detected,
)
from worlds.sws.graph.model import MapObject
from worlds.sws.spatial import COMPASS_8, oriented_frame, project_in_frame

GRID = (60, 60)
CELL_M = 2.0
ORIGIN = (1000.0, 2000.0)
A, B, S, ROAD = "buildings_0", "buildings_1", "buildings_2", "roads_0"


def _block(r0: int, r1: int, c0: int, c1: int) -> list[list[int]]:
    return [[r, c] for r in range(r0, r1) for c in range(c0, c1)]


FEATURES = {
    "buildings": [
        {"cells": _block(20, 25, 20, 25), "building": "yes"},  # A, centroid (22, 22)
        {"cells": _block(25, 30, 20, 25), "building": "yes"},  # B, (27, 22): 10 m north, touching
        {"cells": _block(8, 13, 20, 25), "building": "yes"},  # S, (10, 22): 24 m south, apart
    ],
    # A one-cell road climbing north-east: rows and columns grow together.
    "roads": [{"cells": [[40 + k, 35 + k] for k in range(12)], "highway": "service"}],
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The bake (built, written, read back), its runtime detection D just
    north of B, the loop that places nodes in the world, and its columns."""
    built = build_object_graph(FEATURES, cell_size_m=CELL_M, grid_shape=GRID)
    stem = str(tmp_path_factory.mktemp("compass") / "block")
    save_graph(built, stem)
    graph = load_graph(stem)
    attach_mask_cache(graph, GRID, features=FEATURES)
    car = MapObject(
        id="sam_pending_1", class_name="pois", name="car", tags={"label": "car", "source_tier": "sam3_1_image"},
        centroid=(30, 22), bbox=(30, 21, 31, 22), cell_count=4, orientation=None,
        provenance="detected", confidence=0.9, observation_count=1,
        cells=np.asarray(_block(30, 32, 21, 23), dtype=np.int32),
    )
    det = upsert_detected(graph, car, set())
    ws = WorldState(grid_domain=GridDomain(height=GRID[0], width=GRID[1], cell_size_m=CELL_M))
    loop = SearchLoop(SearchLoopConfig(), ws, ortho_ground_z_m=0.0, tile_origin_xy=ORIGIN, tile_name="t",
                      base_features=FEATURES, compiler=SimpleNamespace(vllm_url="", api_key="", model=""))
    loop.start(graph=graph)
    return SimpleNamespace(graph=graph, columns=built.__dict__["_edge_columns"], loop=loop, det=det)


def _ctx(world, pose=None) -> ToolContext:
    return ToolContext(features=FEATURES, graph=world.graph, tile_name="t::one-compass",
                       cell_size_m=CELL_M, tile_origin_xy=ORIGIN, robot_pose=pose)


def _edge(graph, src: str, dst: str):
    (edge,) = [e for e in graph.edges[src] if e.target_id == dst]
    return edge


def test_the_baked_and_the_runtime_edges(world):
    cols, fids = world.columns, list(world.columns["fids"])
    a, b = fids.index(A), fids.index(B)
    (row,) = [k for k in range(len(cols["src"])) if (cols["src"][k], cols["dst"][k]) == (a, b)]
    assert COMPASS_8[cols["cent_dir"][row]] == "north"
    ab, ba = _edge(world.graph, A, B), _edge(world.graph, B, A)
    assert (ab.relation, ab.centroid_direction) == ("adjacent", "north")
    assert ba.centroid_direction == "south"
    # The runtime upsert's relation update (the sparse walk) reads the same.
    assert _edge(world.graph, B, world.det).centroid_direction == "north"
    assert _edge(world.graph, world.det, B).centroid_direction == "south"


def test_proximity(world):
    near = {h["neighbor_id"]: h["direction"] for h in world.graph.proximity(A, 50.0)}
    assert near[B] == "north" and near[S] == "south"


def test_finds_direction_filter_by_centroid_and_by_edge(world):
    ctx = _ctx(world)
    north = {r["id"]: r for r in search_features(ctx, anchor_feature_id=A, direction="north")}
    south = {r["id"]: r for r in search_features(ctx, anchor_feature_id=A, direction="south")}
    assert B in north and S not in north
    assert S in south and B not in south
    assert (north[B]["bearing_deg"], north[B]["cardinal_direction"]) == (0.0, "north")
    assert (south[S]["bearing_deg"], south[S]["cardinal_direction"]) == (180.0, "south")
    by_edge = search_features(ctx, anchor_feature_id=A, relation="adjacent", direction="north")
    assert [r["id"] for r in by_edge] == [B] and by_edge[0]["cardinal_direction"] == "north"
    assert search_features(ctx, anchor_feature_id=A, relation="adjacent", direction="south") == []


def test_inspects_relations_related_and_axis(world):
    out = get_feature_context(_ctx(world), A, related_to=[B, S])
    (adjacent,) = out["relations"]["adjacent"]
    assert (adjacent["neighbor"], adjacent["direction"]) == (B, "north")
    # B through its edge; S, with no edge, through the on-the-fly fallback.
    assert out["related"][B]["direction"] == "north"
    assert (out["related"][S]["relation"], out["related"][S]["direction"]) == (None, "south")
    road = get_feature_context(_ctx(world), ROAD)
    assert road["orientation"] == 45.0 and road["long_axis_direction"] == "northeast-southwest"


def test_inspects_frames(world):
    a_rc, b_rc = world.graph.nodes[A].centroid, world.graph.nodes[B].centroid
    assert project_in_frame(0.0, a_rc, b_rc, CELL_M) == {"forward_m": 10.0, "left_m": 0.0}
    assert project_in_frame(90.0, a_rc, b_rc, CELL_M) == {"forward_m": 0.0, "left_m": 10.0}
    assert oriented_frame(a_rc, b_rc, min_axis_conf=0.35)["forward_bearing_deg"] == 0.0
    with pytest.raises(TypeError, match="min_axis_conf"):
        oriented_frame(a_rc, b_rc)  # the caller names its axis threshold

    def frame(facing: str) -> dict:
        out = get_feature_context(_ctx(world), A, frame_facing=facing)
        return {n["neighbor"]: (n["forward_m"], n["left_m"]) for n in out["frame_neighbors"]}

    assert frame("north")[B] == (10.0, 0.0) and frame("north")[S] == (-24.0, 0.0)
    assert frame("east")[B] == (0.0, 10.0) and frame("east")[S] == (0.0, -24.0)
    assert get_feature_context(_ctx(world), A, frame_facing=B)["frame_meta"]["forward_bearing_deg"] == 0.0

    # From the drone at A's world position: north-up, whichever way it faces.
    x, y = world.loop.world_xy_for_node(A)
    facing_north = get_feature_context(_ctx(world, SimpleNamespace(x=x, y=y, yaw_deg=0.0)), B)
    facing_east = get_feature_context(_ctx(world, SimpleNamespace(x=x, y=y, yaw_deg=90.0)), B)
    assert facing_north["from_drone"] == facing_east["from_drone"] == {
        "distance_m": 10.0, "bearing_deg": 0.0, "direction": "north"}
    assert get_feature_context(_ctx(world, SimpleNamespace(x=x, y=y, yaw_deg=90.0)), S)["from_drone"][
        "direction"] == "south"


def test_the_stop_packets_bearing(world):
    loop = world.loop
    loop.state.perception_by_step = {0: StopPerception(
        frame=None, corners=None, masks={world.det: {"mask": None, "label": "car"}})}
    stop_xy = loop.world_xy_for_node(A)
    (row,) = detections_in_view(loop.state, frame_idx=0, pose_xy=stop_xy, world_xy=loop.world_xy_for_node)
    assert (row["distance_m"], row["bearing_deg"]) == (16.0, 0)
    assert row["ground"] == f"6 m north of {B}"
    assert "16 m at 0 deg from the stop" in _render_detections_in_view_block([row])


def test_the_judges_neighbours_block(world):
    xy = world.loop.world_xy_for_node
    block = build_runtime_neighbours_block([(A, xy(A))], world.graph, world_xy_resolver=xy)
    assert f"{B} class=buildings world_xy=(1045.0, 2055.0) bearing=0deg dist=10m" in block
    assert f"{S} class=buildings world_xy=(1045.0, 2021.0) bearing=180deg dist=24m" in block


def test_the_sweeps_spatial_check(world):
    leaves = [
        {"id": f"r0::{rel}", "text": f"Is it {rel} of the building?", "referent_fid": A,
         "attribute_axis": "spatial_relation"}
        for rel in ("north", "south")
    ]
    records = cross_pollinate_evidence(
        active_leaf_questions=leaves, candidate_fids=[B], asked_by={},
        world_xy_of=world.loop.world_xy_for_node, classes_covering={},
    )
    score = {r["question_id"]: r["match_score"] for r in records}
    assert score == {"r0::north": 1.0, "r0::south": 0.0}
