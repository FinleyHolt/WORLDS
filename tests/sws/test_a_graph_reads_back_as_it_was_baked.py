"""A baked graph loads back as the bake built it, and a graph baked at
another schema version is refused naming the command that re-bakes it.

The archive's edge columns are sorted by source with their CSR offsets
beside them; the loader reads them as written and materialises a node's
edges when a tool asks for them.
"""

from __future__ import annotations

import numpy as np
import pytest

from worlds.sws.graph import build_object_graph, load_graph, save_graph
from worlds.sws.graph.io import GRAPH_SCHEMA_VERSION

GRID = (30, 30)
FEATURES = {
    "buildings": [
        {"cells": [[r, c] for r in range(5, 9) for c in range(5, 9)], "building": "yes", "name": "Oak"},
        {"cells": [[r, c] for r in range(9, 12) for c in range(5, 9)], "building": "yes", "name": "Elm"},
    ],
    "roads": [{"cells": [[12, c] for c in range(0, 30)], "highway": "residential", "name": "Birch Road"}],
}


@pytest.fixture
def stem(tmp_path):
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    return stem


def test_every_edge_reads_back_as_built(stem):
    graph = load_graph(stem)
    assert graph.cell_size_m == 2.0 and sorted(graph.nodes) == ["buildings_0", "buildings_1", "roads_0"]
    assert sorted((fid, e.target_id, e.relation, e.centroid_direction)
                  for fid in graph.nodes for e in graph.edges[fid]) == [
        ("buildings_0", "buildings_1", "adjacent", "north"),
        ("buildings_1", "buildings_0", "adjacent", "south"),
        ("buildings_1", "roads_0", "adjacent", "east"),
        ("roads_0", "buildings_1", "adjacent", "west"),
    ]


def test_a_graph_baked_at_another_schema_names_its_rebake(stem):
    archive = f"{stem}_graph.npz"
    columns = dict(np.load(archive, allow_pickle=True))
    columns["schema_version"] = np.int32(GRAPH_SCHEMA_VERSION - 1)
    np.savez(archive, **columns)
    with pytest.raises(ValueError, match="python -m benchmarks.citynav.bake_osm_tiles --force") as refused:
        load_graph(stem)
    assert "re-pull" not in str(refused.value)


def test_a_baked_node_holds_the_prior_fields_alone(stem):
    """The bake writes prior nodes only: nodes.json holds their geometry
    summary and tags, not their cells (the features.json beside it carries
    those, and the mask cache reads them there)."""
    import json

    nodes = json.loads(open(f"{stem}_nodes.json").read())
    assert {tuple(sorted(n)) for n in nodes.values()} == {(
        "bbox", "category", "cell_count", "centroid", "id", "name", "orientation",
        "orientation_confidence", "tags")}
    node = load_graph(stem).nodes["buildings_0"]
    assert node.provenance == "prebaked" and node.cells is None and node.track_id is None
