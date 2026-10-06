"""Every bearing a model reads is on the graph's one compass.

Find and Inspect, ``ObjectGraph.proximity`` and the baked edges read a
direction through ``row_sign()``; the sweep's checks, the stop packet's
detection rows and the Judge's neighbours block read the same compass, so a
packet never says one object is both north and south of another. Here an
object sits five rows below another (a larger row): every reader names the
same direction, under the image convention and under rows that run north.
Vacuity floor: the two conventions really give opposite answers.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning.candidate_aggregator import build_runtime_neighbours_block
from worlds.search.loop_state import StopPerception
from worlds.search.stop_round import detections_in_view
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _node(fid: str, centroid: tuple[int, int], provenance: str = "prebaked") -> MapObject:
    r, c = centroid
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=centroid,
                     bbox=(r - 1, c - 1, r + 1, c + 1), cell_count=9, orientation=None,
                     provenance=provenance)


@pytest.mark.parametrize("northward, direction, bearing", [("0", "south", 180), ("1", "north", 0)])
def test_the_detection_row_the_neighbours_and_proximity_agree(monkeypatch, northward, direction, bearing):
    monkeypatch.setenv("SEARCH_ROWS_NORTHWARD", northward)
    graph = ObjectGraph(nodes={
        "buildings_1": _node("buildings_1", (10, 10)),
        "detected_2": _node("detected_2", (15, 10), "detected"),
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
                      base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""))
    loop.start(prebake_graph=graph, runtime_graph=graph)

    (near,) = graph.proximity("buildings_1", 50.0)
    assert near["direction"] == direction

    loop.state.perception_by_step = {0: StopPerception(
        frames=None, corners=None, masks={"detected_2": {"wedge_idx": 0, "mask": None, "label": "car"}})}
    stop_xy = loop.world_xy_for_node("buildings_1")
    (row,) = detections_in_view(loop.state, frame_idx=0, pose_xy=stop_xy, world_xy=loop.world_xy_for_node)
    assert row["bearing_deg"] == bearing

    block = build_runtime_neighbours_block(
        [("buildings_1", stop_xy)], graph, world_xy_resolver=loop.world_xy_for_node,
    )
    assert f"detected_2 class=buildings world_xy=(21.0, 31.0) bearing={bearing}deg" in block
