"""Find and Inspect answer every filter combination as pinned.

Over the tiny bake's two blocks as an episode loads them, with runtime
detections and a looked-at prior folded into the graph, every combination
of Find's filters (text, category, provenance, orientation, size; anchors
by id, list and quoted list, each relation, direction and radius) and of
Inspect's options (relations, within, related_to, across, frame_facing,
with and without a drone pose) is answered through ``tool_answer``, as a Reasoner's call is.
Each group's answers, serialised in their key order, hash to the digest
pinned here, so a restructuring of the tools that moves one byte of one
answer fails. Vacuity floor: the grid's answers are not all alike, and
every Find path (anchored, unanchored, fuzzy, note) answers somewhere.
"""

from __future__ import annotations

import hashlib
import itertools
import json

import pytest

from benchmarks.citynav.run import episode as rc
from worlds.search.llm.tools import ToolContext
from worlds.search.llm.tools.dispatch import tool_answer
from worlds.search.protocol import RobotPose
from worlds.sws.graph.mask_cache import cells_from_source, get_mask_cache
from worlds.sws.graph.model import MapObject, SpatialEdge

#: Per block, the objects the anchored and related calls name.
_PICKS = {
    "birmingham_block_11": ("roads_7", "parking_0", "Nobel Way"),
    "birmingham_block_13": ("roads_1", "buildings_1", "Timet"),
}

_PINNED = {
    "birmingham_block_11/find_unanchored": "99c943cbef6378bd72d2a47356d2592fb1513f8920290fdad8948b44e0220dc5",
    "birmingham_block_11/find_anchored": "13b6ebc8beadbbb0fad03abe73b3268e8a79b7f2ee301e409f80ff9b95d4254c",
    "birmingham_block_11/inspect": "f6e2622faf6348d64c5c08129a2c10dea557ddc0a17e903827345c939ffd8421",
    "birmingham_block_13/find_unanchored": "58e0daf64ef9e1f23040675d0f1219b314db5b3c518432db4b95047dc1c85651",
    "birmingham_block_13/find_anchored": "e6fadebfdf9f85236fbf0acc4996f5a6da2d02965d1eab80d3cac7d9ff62c5c0",
    "birmingham_block_13/inspect": "2f2ab546604747e7546e722cd48489fe1f56eadb221ca4d5d8a0e4a9562106a3",
}


def _ctx(block: str, pose: RobotPose | None) -> ToolContext:
    """The block's context with two cars and a named kiosk segmented beside
    the first pick (each footprint its bbox in the mask cache), one car
    touching it, and the second pick looked at."""
    assets, graph = rc.load_block_graph(block)
    first, second, _ = _PICKS[block]
    r, c = graph.nodes[first].centroid
    for k, (cls, name, colour, dr) in enumerate([
        ("car", None, "red 0.71 / white 0.20", 2), ("car", None, "white 0.80 / gray 0.15", -3),
        ("kiosk", "Gate Kiosk", "gray 0.60", 6),
    ]):
        fid = f"detected_{k}"
        graph.nodes[fid] = MapObject(
            id=fid, class_name=cls, name=name, tags={"source_tier": "sam3_1_image"},
            centroid=(r + dr, c + 1), bbox=(r + dr - 1, c, r + dr + 1, c + 2), cell_count=3 + k,
            orientation=None if k else 40.0, orientation_confidence=0.0 if k else 0.8,
            provenance="detected", observation_count=k + 1, confidence=0.5 + 0.1 * k,
            semantic_attributes={"color": {colour: 2}, "color_conf": {"0.7": 2}},
        )
        node = graph.nodes[fid]
        get_mask_cache(graph).add(fid, cells_from_source(None, node.bbox, assets.grid_shape),
                                  centroid=node.centroid, cell_count=node.cell_count)
    graph.edges.setdefault("detected_0", []).append(
        SpatialEdge(target_id=first, relation="adjacent", centroid_direction="south",
                    centroid_distance_m=4.0))
    looked = graph.nodes[second]
    looked.observation_count = 1
    looked.semantic_attributes = {"color": {"gray 0.55 / white 0.30": 1}, "color_conf": {"0.55": 1}}
    return ToolContext(
        features=assets.base_features, graph=graph, tile_name=f"golden::{block}",
        tile_origin_xy=(assets.bounds.x_min, assets.bounds.y_min), cell_size_m=assets.cell_size_m,
        robot_pose=pose,
    )


def _args(**kw) -> dict:
    return {k: v for k, v in kw.items() if v is not None}


def _find_unanchored() -> list[dict]:
    queries = [None, "Timet", "service", "timet industrial", "red car", "red", "car", "zebra",
               "nobel wy", "Nobel", "univ hosp", "parking lot", "kiosk", "gate", "private service"]
    categories = [None, "roads", "road", "Buildings", "car", "water"]
    provenance = [None, "prior", "prior_confirmed", "runtime"]
    orientation = [(None, None, None), (80.0, 120.0, None), (160.0, 20.0, 0.5)]
    size = [(None, None), (5, None), (None, 50)]
    return [
        _args(query=q, category=c, provenance_filter=p, orientation_min=o[0], orientation_max=o[1],
              min_orientation_confidence=o[2], min_cell_count=s[0], max_cell_count=s[1])
        for q, c, p, o, s in itertools.product(queries, categories, provenance, orientation, size)
    ]


def _find_anchored(block: str) -> list[dict]:
    first, second, _ = _PICKS[block]
    anchors = [first, second, "detected_0", [first, second], json.dumps([first, second]), "nope"]
    return [
        _args(anchor_feature_id=a, relation=rel, direction=d, radius_m=rad, query=q, provenance_filter=p)
        for a, rel, d, rad, q, p in itertools.product(
            anchors, [None, "adjacent", "overlaps", "contains"], [None, "north", "southwest", "up"],
            [None, 5.0, 40.0, 500.0], [None, "service"], [None, "runtime"],
        )
    ]


def _inspect(block: str, ids: list[str]) -> list[dict]:
    first, second, name = _PICKS[block]
    options = [
        {}, {"include_relations": ["adjacent"]}, {"include_relations": ["bogus"]},
        {"within_m": 30.0}, {"within_m": 80.0, "within_top_k": 2, "within_categories": ["roads"]},
        {"within_m": 30.0, "within_top_k": 0},
        {"related_to": [name, first, "nope", "Gate Kiosk"]},
        {"related_to": [name, second], "related_to_radius_m": 50.0},
        {"related_to": [name, "Gate Kiosk"], "related_to_radius_m": 1000.0},
        {"include_across_neighbors": True},
        *({"frame_facing": f} for f in ("north", "southwest", first, name, "Gate Kiosk", "nowhere", "")),
        {"within_m": 60.0, "related_to": [second], "include_across_neighbors": True, "frame_facing": second},
    ]
    return [dict(o, feature_id=fid) for fid in [*ids, "nope"] for o in options]


def _answers(ctx: ToolContext, name: str, calls: list[dict]) -> list:
    return [tool_answer(ctx, name, args) for args in calls]


def _digest(answers: list) -> str:
    return hashlib.sha256(json.dumps(answers, default=str).encode()).hexdigest()


@pytest.mark.parametrize("block", sorted(_PICKS))
def test_find_and_inspect_answer_every_combination_as_pinned(on_tiny_bake, block):
    pose = RobotPose(x=1250.0, y=1230.0, z=60.0, yaw_deg=30.0)
    ctx = _ctx(block, pose)
    unanchored = _answers(ctx, "search_features", _find_unanchored())
    anchored = _answers(ctx, "search_features", _find_anchored(block))
    ids = sorted(ctx.graph.nodes)
    inspect = (_answers(ctx, "get_feature_context", _inspect(block, ids))
               + _answers(_ctx(block, None), "get_feature_context", _inspect(block, ids)))
    # Vacuity floor: the grid reaches every path, and the answers differ.
    rows = [r for a in unanchored + anchored for r in a]
    assert any("score" in r for r in rows), "the fuzzy fallback never answered"
    assert any("note" in r for r in rows) and any("error" in r for r in rows)
    assert any("distance_m_by_anchor" in r for r in rows) and any(r.get("relation") for r in rows)
    assert {r.get("provenance_state") for r in rows} >= {"prior", "prior_confirmed", "runtime"}
    for answers in (unanchored, anchored, inspect):
        assert len({json.dumps(a, default=str) for a in answers}) > 25
    assert any("frame_neighbors" in a for a in inspect) and any("across_neighbors" in a for a in inspect)

    got = {f"{block}/find_unanchored": _digest(unanchored), f"{block}/find_anchored": _digest(anchored),
           f"{block}/inspect": _digest(inspect)}
    assert got == {k: v for k, v in _PINNED.items() if k.startswith(block)}
