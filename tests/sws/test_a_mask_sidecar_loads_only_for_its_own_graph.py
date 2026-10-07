"""The bake's ``_mask_cache.npz`` sidecar loads only over the graph it was
saved from, fid for fid; any other node set rebuilds."""
from __future__ import annotations

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache
from worlds.sws.graph.mask_cache import load_mask_cache, save_mask_cache

GRID = (20, 20)


def _graph(n: int) -> ObjectGraph:
    nodes = {
        f"parking_{i}": MapObject(
            id=f"parking_{i}", class_name="parking", name=None, tags={},
            centroid=(2 + 4 * i, 2), bbox=(1 + 4 * i, 1, 3 + 4 * i, 3), cell_count=9,
            orientation=None)
        for i in range(n)
    }
    return ObjectGraph(nodes=nodes, edges={}, cell_size_m=2.0)


def test_the_sidecar_restores_every_row_of_its_own_graph(tmp_path):
    stem = str(tmp_path / "block")
    save_mask_cache(stem, attach_mask_cache(_graph(3), GRID))
    cache = load_mask_cache(stem, _graph(3), expected_grid_shape=GRID)
    assert cache is not None and cache.fids == ["parking_0", "parking_1", "parking_2"]


def test_a_sidecar_of_another_node_set_rebuilds(tmp_path):
    stem = str(tmp_path / "block")
    save_mask_cache(stem, attach_mask_cache(_graph(3), GRID))
    assert load_mask_cache(stem, _graph(2), expected_grid_shape=GRID) is None
    assert load_mask_cache(stem, _graph(4), expected_grid_shape=GRID) is None
