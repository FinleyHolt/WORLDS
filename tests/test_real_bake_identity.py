"""The cells path must reproduce the rasterising path on real CityNav bakes.

``MaskCache`` stores footprints as cell lists, and the bake and the
runtime upsert hand it cells directly rather than a rasterised (H, W)
mask for it to scan back. That is what keeps a cumulative ingest linear
in mapped area instead of quadratic, and it is only safe if the two
routes agree exactly. SR is a function of the graph, and the graph is a
function of what lands in this cache.

``tests/test_sparse_edges_identity.py`` pins the same guarantee on
synthetic input. This file pins it on the shipped bake. ``tiles/`` is not
distributed with the repo, so every case here skips when it is absent;
bake ``tiles/citynav_2m_osmv3_v1/`` with ``worlds.bench.bake_osm_tiles``
to run them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from worlds.sws.graph.mask_cache import (
    MaskCache,
    build_mask_cache,
    cells_for_node,
)
from worlds.sws.graph.model import MapObject, ObjectGraph

_TILE_DIR = Path(__file__).resolve().parents[1] / "tiles" / "citynav_2m_osmv3_v1"


def _tile_stems() -> list[str]:
    if not _TILE_DIR.is_dir():
        return []
    return sorted(p.name[: -len("_nodes.json")] for p in _TILE_DIR.glob("*_nodes.json"))


_STEMS = _tile_stems()
needs_tiles = pytest.mark.skipif(
    not _STEMS, reason="no baked tiles under tiles/citynav_2m_osmv3_v1/"
)


def _node(fid: str, raw: dict) -> MapObject:
    return MapObject(
        id=fid,
        class_name=raw.get("category") or "buildings",
        name=None,
        tags={},
        centroid=tuple(raw["centroid"]),
        bbox=tuple(raw["bbox"]),
        cell_count=int(raw["cell_count"]),
        orientation=None,
        orientation_confidence=0.0,
    )


def _rasterised(node: MapObject, grid, cells_hint=None) -> np.ndarray:
    """The rasterise-then-scan route: paint the node's cells (``cells_hint``,
    else ``node.cells``) into an (H, W) mask, or its clipped bbox when it has
    none, and scan the mask back."""
    H, W = grid
    mask = np.zeros((H, W), dtype=bool)
    src = cells_hint if cells_hint is not None else node.cells
    cells = np.asarray(src if src is not None else [], dtype=np.int64).reshape(-1, 2)
    if cells.size:
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < H) & (cells[:, 1] >= 0) & (cells[:, 1] < W)
        mask[cells[ok, 0], cells[ok, 1]] = True
    else:
        r0, c0, r1, c1 = node.bbox
        r0, c0, r1, c1 = max(0, r0), max(0, c0), min(H - 1, r1), min(W - 1, c1)
        if r1 >= r0 and c1 >= c0:
            mask[r0 : r1 + 1, c0 : c1 + 1] = True
    return np.flatnonzero(mask.reshape(-1)).astype(np.int32)


def _load(stem: str):
    nodes = json.loads((_TILE_DIR / f"{stem}_nodes.json").read_text())
    raw = [
        np.asarray(n["cells"], dtype=np.int64).reshape(-1, 2)
        for n in nodes.values()
        if n.get("cells")
    ]
    H = int(max(c[:, 0].max() for c in raw)) + 1
    W = int(max(c[:, 1].max() for c in raw)) + 1
    return nodes, (H, W)


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_cells_for_node_matches_the_rasterised_mask(stem):
    nodes, grid = _load(stem)
    for fid, raw in nodes.items():
        node = _node(fid, raw)
        hint = raw.get("cells")

        want = _rasterised(node, grid, cells_hint=hint)
        got = cells_for_node(node, grid, cells_hint=hint)
        np.testing.assert_array_equal(got, want, err_msg=f"{stem}/{fid} via hint")

        # The other route in: node.cells, as the runtime stamps it.
        node.cells = np.asarray(hint, dtype=np.int64) if hint else None
        want2 = _rasterised(node, grid)
        np.testing.assert_array_equal(
            cells_for_node(node, grid), want2, err_msg=f"{stem}/{fid} via node.cells"
        )

        # The prebake matcher divides by this; a drift here moves SR.
        assert got.size == int(raw["cell_count"]), f"{stem}/{fid} cell_count"


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_built_cache_matches_the_rasterising_build(stem):
    nodes, grid = _load(stem)
    graph_nodes, features = {}, {"buildings": []}
    for i, raw in enumerate(nodes.values()):
        graph_nodes[f"buildings_{i}"] = _node(f"buildings_{i}", raw)
        features["buildings"].append({"cells": raw["cells"]})
    graph = ObjectGraph(
        nodes=graph_nodes,
        edges={fid: [] for fid in graph_nodes},
        cell_size_m=2.0,
    )

    got = build_mask_cache(graph, grid, features=features)

    want = MaskCache(grid, cell_size_m=2.0, initial_capacity=max(64, len(graph_nodes)))
    for i, (fid, node) in enumerate(graph.nodes.items()):
        want.add(
            fid,
            _rasterised(node, grid, cells_hint=features["buildings"][i]["cells"]),
            centroid=(float(node.centroid[0]), float(node.centroid[1])),
            cell_count=int(node.cell_count),
        )

    assert got.fids == want.fids
    np.testing.assert_array_equal(got.centroids, want.centroids)
    np.testing.assert_array_equal(got.cell_counts, want.cell_counts)
    for i in range(len(got)):
        np.testing.assert_array_equal(got.cells_flat(i), want.cells_flat(i))
