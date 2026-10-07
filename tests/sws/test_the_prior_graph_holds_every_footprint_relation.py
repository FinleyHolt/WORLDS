"""The prior graph holds every footprint relation its rows have, both
directions, and its nodes are prior nodes."""

from __future__ import annotations

from worlds.sws.graph import build_object_graph

GRID = (30, 30)
FEATURES = {
    "buildings": [
        {"cells": [[r, c] for r in range(5, 9) for c in range(5, 9)], "building": "yes", "name": "Oak"},
        {"cells": [[r, c] for r in range(9, 12) for c in range(5, 9)], "building": "yes", "name": "Elm"},
    ],
    "roads": [{"cells": [[12, c] for c in range(0, 30)], "highway": "residential", "name": "Birch Road"}],
}


def test_every_edge_and_node_is_the_priors():
    graph = build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID)
    assert graph.cell_size_m == 2.0 and sorted(graph.nodes) == ["buildings_0", "buildings_1", "roads_0"]
    assert sorted((fid, e.target_id, e.relation, e.centroid_direction)
                  for fid in graph.nodes for e in graph.edges[fid]) == [
        ("buildings_0", "buildings_1", "adjacent", "north"),
        ("buildings_1", "buildings_0", "adjacent", "south"),
        ("buildings_1", "roads_0", "adjacent", "east"),
        ("roads_0", "buildings_1", "adjacent", "west"),
    ]
    assert all(n.provenance == "prebaked" and n.track_id is None for n in graph.nodes.values())
