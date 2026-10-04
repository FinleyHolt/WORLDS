"""The prior is OSM tags, verbatim, and nothing else.

Every node of every baked block carries ``tags.source == "osm"``, no node
carries a CityRefer id or description, and no class only perception can
supply (car, bike, street furniture) exists before flight. The vacuity
floor is the census: at least 30 blocks are on disk, and each block's node
count is within 10% of the OSM row count it was baked from, read from the
source ``_features.json`` when the source bake is beside the tile dir and
from the block's ``bake.v1_graph`` stamp otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worlds.bench.bake_osm_tiles import CATEGORIES
from worlds.bench.paths import TILES_DIR
from worlds.sws.graph import load_graph

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STEMS = (
    sorted(p.name[: -len("_graph.npz")] for p in TILES_DIR.glob("*_graph.npz"))
    if TILES_DIR.is_dir()
    else []
)
needs_tiles = pytest.mark.skipif(not _STEMS, reason=f"no baked tiles under {TILES_DIR}")

# Classes the OSM prior never carries; a car on the map before flight is the
# CityRefer prior leaking back in.
_PERCEPTION_ONLY = frozenset({"car", "cars", "bike", "bikes", "street_furniture"})


@needs_tiles
def test_bake_covers_the_benchmark_blocks():
    assert len(_STEMS) >= 30, _STEMS


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_every_prior_node_is_osm(stem):
    graph = load_graph(str(TILES_DIR / stem))
    assert graph.nodes, stem
    for fid, node in graph.nodes.items():
        assert not fid.startswith("cityref_"), fid
        assert node.provenance == "prebaked", fid
        assert node.tags.get("source") == "osm", (fid, node.tags)
        assert "cityref_id" not in node.tags, fid
        assert "object_type" not in node.tags, fid
        assert not node.descriptions, fid
        assert node.class_name in CATEGORIES, (fid, node.class_name)
        assert node.class_name not in _PERCEPTION_ONLY, (fid, node.class_name)


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_node_count_matches_the_osm_census(stem):
    meta = json.loads((TILES_DIR / f"{stem}_meta.json").read_text())
    stamp = meta["bake"]["v1_graph"]
    src = _REPO_ROOT / stamp["source_dir"] / f"{stem}_features.json"
    if src.exists():
        n_rows = len(json.loads(src.read_text())["prior"])
        assert n_rows == int(stamp["n_rows"]), (stem, n_rows, stamp["n_rows"])
    else:
        n_rows = int(stamp["n_rows"])
    graph = load_graph(str(TILES_DIR / stem))
    assert n_rows > 0
    assert abs(len(graph.nodes) - n_rows) <= 0.1 * n_rows, (stem, len(graph.nodes), n_rows)
