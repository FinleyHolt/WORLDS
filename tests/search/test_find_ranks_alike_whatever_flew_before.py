"""Find ranks an episode's answers the same whatever the worker flew before.

One worker flies the episodes of a block one after another, and Find weighs
query tokens by their rarity on the tile (IDF). The weights were cached per
tile from the first feature index a query saw, runtime detections included,
so a later episode ranked its answers with an earlier episode's detections.
The weights come from the tile's prior alone. Here episode B runs once in a
fresh worker and once after episode A, whose detections make "brick" common;
B's ranking must not move. A fresh worker is a tile name no search has seen.
Vacuity floor: on a tile whose prior makes "brick" common the two rows B
ranks trade places, so the weights decide their order.
"""

from __future__ import annotations

import uuid

import pytest

from worlds.search.llm.tools import ToolContext, search_features
from worlds.sws.graph.model import MapObject, ObjectGraph

_PRIOR = [
    {"name": "Brick Works", "tags": {"building": "garage"}},
    {"name": "Garage Row", "tags": {"building": "yes", "building:material": "brick"}},
    {"name": "Oak Garage", "tags": {"building": "garage"}},
    {"name": "Elm Garage", "tags": {"building": "garage"}},
]


def _node(fid: str, cls: str, name: str | None, tags: dict, rc: int, provenance: str) -> MapObject:
    return MapObject(
        id=fid, class_name=cls, name=name, tags=tags, centroid=(rc, rc),
        bbox=(rc, rc, rc + 1, rc + 1), cell_count=4, orientation=None, provenance=provenance,
    )


def _ctx(tile: str, n_brick_detections: int = 0, prior: list[dict] = _PRIOR) -> ToolContext:
    """An episode on ``tile``: its prior, and ``n_brick_detections`` brick
    walls segmented in flight."""
    features = {"buildings": [dict(f, cells=[[i * 5, i * 5]]) for i, f in enumerate(prior)]}
    nodes = {
        f"buildings_{i}": _node(f"buildings_{i}", "buildings", f["name"], f["tags"], i * 5, "prebaked")
        for i, f in enumerate(prior)
    }
    for k in range(n_brick_detections):
        fid = f"detected_{k}"
        nodes[fid] = _node(fid, "wall", None, {"material": "brick", "source_tier": "sam3_1_image"}, 40 + k, "detected")
    graph = ObjectGraph(nodes=nodes, edges={}, cell_size_m=2.0)
    return ToolContext(grid_shape=(200, 200), features=features, tile_name=tile,
                       graph=graph, cell_size_m=2.0)


def _ranked(ctx: ToolContext) -> list[str]:
    return [row["id"] for row in search_features(ctx, query="brick garage") if "id" in row]


def _a_tile() -> str:
    """A tile no worker has searched yet, as a fresh worker meets it."""
    return f"citynav::test_block_idf_{uuid.uuid4().hex}"


def test_episode_b_ranks_the_same_alone_and_after_episode_a():
    alone = _ranked(_ctx(_a_tile()))
    tile = _a_tile()
    _ranked(_ctx(tile, n_brick_detections=30))
    after_a = _ranked(_ctx(tile))
    assert after_a == alone == ["buildings_0", "buildings_1"]


def test_the_weights_decide_the_order_of_the_two_rows():
    """On a tile whose prior is full of brick, "brick" weighs little and the
    two rows trade places: the order is the weights'."""
    common = _PRIOR + [{"name": f"Brick Wall {i}", "tags": {"barrier": "wall"}} for i in range(30)]
    assert _ranked(_ctx(_a_tile(), prior=common))[:2] == ["buildings_1", "buildings_0"]


def test_a_tool_context_names_its_tile():
    """The per-tile caches are keyed by the tile's name, so a context
    without one is refused rather than keyed by its object id."""
    with pytest.raises(ValueError, match="tile's name"):
        ToolContext(grid_shape=(10, 10), features={}, cell_size_m=2.0,
                    graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0))
