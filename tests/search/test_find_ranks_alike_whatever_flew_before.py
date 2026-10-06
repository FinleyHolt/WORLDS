"""Find ranks an episode's answers the same whatever the worker flew before.

One worker flies the episodes of a block one after another, and Find weighs
query tokens by their rarity on the tile (IDF). The weights were cached per
tile from the first feature index a query saw, runtime detections included,
so a later episode ranked its answers with an earlier episode's detections.
The weights come from the tile's prior alone. Here episode B runs once in a
fresh worker and once after episode A, whose detections make "brick" common;
B's ranking must not move. Vacuity floor: the two rows B ranks trade places
when "brick" is weighed as common, so the weights decide their order.
"""

from __future__ import annotations

import pytest

from worlds.search.llm.tools import index
from worlds.search.llm.tools import ToolContext, search_features
from worlds.sws.graph.model import MapObject, ObjectGraph

_TILE = "citynav::test_block_idf"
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


def _ctx(n_brick_detections: int) -> ToolContext:
    features = {"buildings": [dict(f, cells=[[i * 5, i * 5]]) for i, f in enumerate(_PRIOR)]}
    nodes = {
        f"buildings_{i}": _node(f"buildings_{i}", "buildings", f["name"], f["tags"], i * 5, "prebaked")
        for i, f in enumerate(_PRIOR)
    }
    for k in range(n_brick_detections):
        fid = f"detected_{k}"
        nodes[fid] = _node(fid, "wall", None, {"material": "brick"}, 40 + k, "detected")
    graph = ObjectGraph(nodes=nodes, edges={}, cell_size_m=2.0)
    return ToolContext(scene=[], grid_shape=(100, 100), features=features, tile_name=_TILE,
                       graph=graph, cell_size_m=2.0)


def _ranked(ctx: ToolContext) -> list[str]:
    return [row["id"] for row in search_features(ctx, query="brick garage") if "id" in row]


@pytest.fixture(autouse=True)
def _fresh_worker(monkeypatch):
    monkeypatch.setattr(index, "_TILE_IDF_CACHE", {})


def test_episode_b_ranks_the_same_alone_and_after_episode_a(monkeypatch):
    alone = _ranked(_ctx(n_brick_detections=0))
    monkeypatch.setattr(index, "_TILE_IDF_CACHE", {})
    _ranked(_ctx(n_brick_detections=30))
    after_a = _ranked(_ctx(n_brick_detections=0))
    assert after_a == alone == ["buildings_0", "buildings_1"]


def test_the_weights_decide_the_order_of_the_two_rows():
    ctx = _ctx(n_brick_detections=0)
    q = ["brick", "garage"]
    rows = {fid: ctx._feature_index[fid]["feature"] for fid in ("buildings_0", "buildings_1")}

    def order(idf):
        score = {fid: index._score_candidate(q, "brick garage", {"name": f["name"], "cell_count": 1}, f, idf)
                 for fid, f in rows.items()}
        return sorted(score, key=score.get, reverse=True)

    assert order({"brick": 3.0, "garage": 1.2}) == ["buildings_0", "buildings_1"]
    assert order({"brick": 1.1, "garage": 1.2}) == ["buildings_1", "buildings_0"]
