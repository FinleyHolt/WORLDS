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

The bake built from it is checked node by node, on the tiny bake every run
bakes (``tiny_bake``) and on the full bake when one is on disk
(``tiles/citynav_2m_osmv3_v1`` by default): every node ``source: osm``, no
CityRefer id or description, no class only perception can supply (car, bike,
street furniture), and each block's node count within 10% of the OSM rows it
was baked from. Only the full bake's coverage of every block needs the full
bake.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from benchmarks.citynav.bake_osm_tiles import features_set_sha256
from benchmarks.citynav.paths import PROVENANCE_SIDECAR
from worlds.sws.osm_prior import CATEGORIES
from benchmarks.citynav.paths import REPO_ROOT, tiles_dir
from worlds.sws.graph import load_graph

_REPO_ROOT = REPO_ROOT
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
# The bake: the tiny bake in every run, and the full one when it is on disk
# ---------------------------------------------------------------------------

TILES_DIR = tiles_dir()
_REAL_STEMS = (
    sorted(p.name[: -len("_graph.npz")] for p in TILES_DIR.glob("*_graph.npz"))
    if TILES_DIR.is_dir()
    else []
)
#: The blocks of the ``tiny_bake`` fixture, baked from this prior by the
#: repo's own baker in every run.
_TINY = ("birmingham_block_11", "birmingham_block_13")
#: Every baked block a node test reads: the tiny bake's and the full bake's.
_BAKED = [("tiny", stem) for stem in _TINY] + [("full", stem) for stem in _REAL_STEMS]

# Classes the OSM prior never carries; a car on the map before flight is the
# CityRefer prior leaking back in.
_PERCEPTION_ONLY = frozenset({"car", "cars", "bike", "bikes", "street_furniture"})


@pytest.fixture
def baked(request, tiny_bake):
    """``(tiles dir, stem)`` for a ``_BAKED`` entry."""
    which, stem = request.param
    assert which == "full" or stem in tiny_bake.blocks, stem
    return (tiny_bake.tiles if which == "tiny" else TILES_DIR), stem


def _ids(entry) -> str:
    return f"{entry[0]}:{entry[1]}"


def test_bake_covers_the_benchmark_blocks():
    """The full bake holds every block the prior ships. Needs the full bake on
    disk; a partial one is not it, so this skips rather than fails."""
    if len(_REAL_STEMS) < PAPER_BLOCKS:
        pytest.skip(f"no full bake under {TILES_DIR} ({len(_REAL_STEMS)} of {PAPER_BLOCKS} blocks)")
    assert set(_REAL_STEMS) >= set(_PRIOR_BLOCKS), sorted(set(_PRIOR_BLOCKS) - set(_REAL_STEMS))


@pytest.mark.parametrize("baked", _BAKED, indirect=True, ids=_ids)
def test_every_prior_node_is_osm(baked):
    tiles, stem = baked
    graph = load_graph(str(tiles / stem))
    assert graph.nodes, stem
    for fid, node in graph.nodes.items():
        assert not fid.startswith("cityref_"), fid
        assert node.provenance == "prebaked", fid
        assert node.tags.get("source") == "osm", (fid, node.tags)
        assert "cityref_id" not in node.tags, fid
        assert "object_type" not in node.tags, fid
        assert node.class_name in CATEGORIES, (fid, node.class_name)
        assert node.class_name not in _PERCEPTION_ONLY, (fid, node.class_name)


@pytest.mark.parametrize("baked", _BAKED, indirect=True, ids=_ids)
def test_no_baked_node_record_carries_a_description(baked):
    tiles, stem = baked
    records = json.loads((tiles / f"{stem}_nodes.json").read_text())
    assert records, stem
    for fid, record in records.items():
        assert not ({"description", "descriptions"} & set(record)), fid


@pytest.mark.parametrize("baked", _BAKED, indirect=True, ids=_ids)
def test_node_count_matches_the_osm_census(baked):
    tiles, stem = baked
    meta = json.loads((tiles / f"{stem}_meta.json").read_text())
    stamp = meta["bake"]["v1_graph"]
    source_dir = Path(json.loads((tiles / PROVENANCE_SIDECAR).read_text())["blocks"][stem]["source_dir"])
    src = (source_dir if source_dir.is_absolute() else _REPO_ROOT / source_dir) / f"{stem}_features.json"
    if src.exists():
        n_rows = len(json.loads(src.read_text())["prior"])
        assert n_rows == int(stamp["n_rows"]), (stem, n_rows, stamp["n_rows"])
    else:
        n_rows = int(stamp["n_rows"])
    graph = load_graph(str(tiles / stem))
    assert n_rows > 0
    assert abs(len(graph.nodes) - n_rows) <= 0.1 * n_rows, (stem, len(graph.nodes), n_rows)
