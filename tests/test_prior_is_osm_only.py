"""The prior is OSM tags, verbatim, and nothing else.

Two layers, each checked where it lives.

The shipped prior, ``tiles/citynav_2m_osmv3``, is checked on every run (CPU
only, no bake needed): every row is ``source: osm`` and carries its OSM id; no
row carries a field of CityRefer's object record (its id, type, position,
dimension, contour, map name, or descriptions), so a ``name`` on a row can
only be the OSM tag; no value is one of CityRefer's object-type labels; each
block's census matches its own ``_meta.json``; and the set is the prior the
paper flew, 8,450 objects over 34 blocks under the features-set hash
``tiles/README.md`` names.

The bake built from it, when one is on disk (``tiles/citynav_2m_osmv3_v1`` by
default), is checked node by node: every node ``source: osm``, no CityRefer id
or description, no class only perception can supply (car, bike, street
furniture), and each block's node count within 10% of the OSM rows it was
baked from.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from worlds.bench.bake_osm_tiles import CATEGORIES, PROVENANCE_SIDECAR, features_set_sha256
from worlds.bench.paths import tiles_dir
from worlds.sws.graph import load_graph

_REPO_ROOT = Path(__file__).resolve().parents[1]
PRIOR_DIR = _REPO_ROOT / "tiles" / "citynav_2m_osmv3"
_PRIOR_BLOCKS = sorted(p.name[: -len("_features.json")] for p in PRIOR_DIR.glob("*_features.json"))

#: The prior the paper flew (tiles/README.md).
PAPER_FEATURES_SET_SHA256 = "0a69a5ffe1cff8a31da8f780d87e493b87e78ed79dabf7187a7108a0fe6b015d"
PAPER_BLOCKS, PAPER_OBJECTS = 34, 8450

#: The fields of a CityRefer object record (``objects.json``) that are not
#: also OSM tag keys, plus the id a CityRefer join would leave behind.
_CITYREFER_FIELDS = frozenset(
    {"id", "map_name", "object_type", "position", "dimension", "contour", "descriptions", "cityref_id"}
)
#: CityRefer's object-type labels: a value equal to one is a CityRefer class.
_CITYREFER_TYPES = frozenset({
    "Bike", "Bridge", "Building", "Car", "Footpath", "Ground", "HighVegetation", "Parking",
    "Rail", "StreetFurniture", "TrafficRoad", "Wall", "Water",
})
_OSM_ID = re.compile(r"\('(node|way|relation)', \d+\)")


def _prior(block: str) -> tuple[list[dict], dict]:
    rows = json.loads((PRIOR_DIR / f"{block}_features.json").read_text())["prior"]
    meta = json.loads((PRIOR_DIR / f"{block}_meta.json").read_text())
    return rows, meta


def test_the_shipped_prior_is_the_papers():
    assert len(_PRIOR_BLOCKS) == PAPER_BLOCKS, _PRIOR_BLOCKS
    assert sum(len(_prior(b)[0]) for b in _PRIOR_BLOCKS) == PAPER_OBJECTS
    assert features_set_sha256(PRIOR_DIR) == PAPER_FEATURES_SET_SHA256


@pytest.mark.parametrize("block", _PRIOR_BLOCKS)
def test_every_shipped_row_is_osm_and_carries_nothing_from_cityrefer(block):
    rows, _ = _prior(block)
    assert rows, block
    for i, row in enumerate(rows):
        assert row.get("source") == "osm", (block, i)
        assert _OSM_ID.fullmatch(str(row.get("osm_id"))), (block, i, row.get("osm_id"))
        assert not (_CITYREFER_FIELDS & set(row)), (block, i, sorted(_CITYREFER_FIELDS & set(row)))
        labels = {v for v in row.values() if isinstance(v, str)} & _CITYREFER_TYPES
        assert not labels, (block, i, labels)


@pytest.mark.parametrize("block", _PRIOR_BLOCKS)
def test_every_shipped_block_matches_its_meta(block):
    rows, meta = _prior(block)
    assert meta["block"] == meta["map_name"] == block
    assert meta["source"] == "osm_only" and meta["osm_only"] is True
    assert meta["provenance"]["prior"] == "osm"
    assert meta["n_objects"] == len(rows)
    counts = meta["bake_counts"]
    named = sum(1 for row in rows if row.get("name"))
    assert counts["named_kept"] == named, (block, counts["named_kept"], named)
    assert counts["named_kept"] + counts["unnamed_kept"] == len(rows)


# ---------------------------------------------------------------------------
# The bake, when one exists
# ---------------------------------------------------------------------------

TILES_DIR = tiles_dir()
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
        assert node.class_name in CATEGORIES, (fid, node.class_name)
        assert node.class_name not in _PERCEPTION_ONLY, (fid, node.class_name)


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_no_baked_node_record_carries_a_description(stem):
    records = json.loads((TILES_DIR / f"{stem}_nodes.json").read_text())
    assert records, stem
    for fid, record in records.items():
        assert not ({"description", "descriptions"} & set(record)), fid


@needs_tiles
@pytest.mark.parametrize("stem", _STEMS)
def test_node_count_matches_the_osm_census(stem):
    meta = json.loads((TILES_DIR / f"{stem}_meta.json").read_text())
    stamp = meta["bake"]["v1_graph"]
    baked = json.loads((TILES_DIR / PROVENANCE_SIDECAR).read_text())["blocks"][stem]
    src = _REPO_ROOT / baked["source_dir"] / f"{stem}_features.json"
    if src.exists():
        n_rows = len(json.loads(src.read_text())["prior"])
        assert n_rows == int(stamp["n_rows"]), (stem, n_rows, stamp["n_rows"])
    else:
        n_rows = int(stamp["n_rows"])
    graph = load_graph(str(TILES_DIR / stem))
    assert n_rows > 0
    assert abs(len(graph.nodes) - n_rows) <= 0.1 * n_rows, (stem, len(graph.nodes), n_rows)
