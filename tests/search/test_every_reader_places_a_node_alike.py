"""Every reader places a graph node where the others do.

A runtime detection's centroid is fractional (the mean of its footprint
cells); the commit (``SearchLoop.world_xy_for_node``), the tour's stop
(``tour_synth``) and Inspect's ``world_xy`` all place it through
``sws.spatial.cell_centre_xy``, so the drone commits on the spot the tour
flew over and Inspect reported, not one truncated a cell away.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.wire import map_object
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.llm.tools import ToolContext
from worlds.search.llm.tools.inspect_feature import get_feature_context
from worlds.search.reasoning.tour_synth import _target_xy
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import ObjectGraph
from worlds.sws.spatial import cell_centre_xy

ORIGIN, CELL = (1000.0, 2000.0), 2.0


def test_a_fractional_centroid_is_placed_alike_by_every_reader():
    car = map_object("detected_3", (45, 20), cls="car", provenance="detected")
    car.centroid = (45.75, 20.5)
    graph = ObjectGraph(nodes={car.id: car}, edges={}, cell_size_m=CELL)
    want = cell_centre_xy(45.75, 20.5, ORIGIN, CELL)

    world = WorldState(grid_domain=GridDomain(height=100, width=100, cell_size_m=CELL))
    loop = SearchLoop(SearchLoopConfig(), world, ortho_ground_z_m=0.0, tile_origin_xy=ORIGIN, tile_name="t::alike",
                      base_features={}, compiler=SimpleNamespace(vllm_url="u", api_key="", model="m"))
    loop.start(graph=graph)
    assert loop.world_xy_for_node("detected_3") == pytest.approx(want)
    assert _target_xy(graph, "detected_3", (*ORIGIN, 1200.0, 2200.0), CELL) == pytest.approx(want)
    ctx = ToolContext(grid_shape=(100, 100), features={}, graph=graph, cell_size_m=CELL,
                      tile_origin_xy=ORIGIN, tile_name="t::alike")
    assert get_feature_context(ctx, "detected_3")["world_xy"] == pytest.approx(list(want), abs=0.01)
