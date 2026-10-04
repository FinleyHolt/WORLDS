"""Filesystem paths for the CityNav integration.

Resolves everything via env vars so the same code runs anywhere without
edits:

- ``SEARCH_CITYNAV_DATA`` (preferred) or ``CITYNAV_ROOT`` for the dataset
  root produced by ``scripts/fetch_upstream.sh``
  (``data/citynav/*.json``, ``data/cityrefer/*``, ``raw_ply/*``).
- ``SEARCH_CITYNAV_TILES`` for the prebaked feature-graph tile sidecars
  (defaults to ``<repo>/tiles/citynav_2m_osmv3_v1``, baked by
  ``worlds.bench.bake_osm_tiles`` from the tags-verbatim OSM bake).
- ``SEARCH_CITYNAV_RGBD_DIR`` for the upstream-rasterized RGBD tiles
  (defaults to ``$CITYNAV_ROOT/data/rgbd_upstream``; baked by
  ``scripts/bake_data.sh``).

The default root is ``~/datasets/citynav`` (what ``fetch_upstream.sh``
creates); override via the env vars above.
"""

from __future__ import annotations

import os
from pathlib import Path

CITYNAV_ROOT = (
    Path(
        os.environ.get(
            "SEARCH_CITYNAV_DATA",
            os.environ.get(
                "CITYNAV_ROOT",
                str(Path.home() / "datasets" / "citynav"),
            ),
        )
    )
    .expanduser()
    .resolve()
)

DATA_DIR = CITYNAV_ROOT / "data"
# Episode splits live under the canonical CityNav layout.
SPLITS_DIR = (DATA_DIR / "citynav").resolve()
OBJECTS_JSON = DATA_DIR / "cityrefer" / "objects.json"
RGBD_DIR = DATA_DIR / "rgbd"

# Upstream CityNav prebaked 0.1 m/px nadir rasters, the source the
# ``observation_backend: ortho`` crop is built from. Kept in a SEPARATE dir from
# ``RGBD_DIR`` because the upstream ``<map>.png`` (0.1 m/px RGB ortho) share
# filenames with this repo's own ``RGBD_DIR/<map>.png`` placeholders
# (1 m/px mean-RGB). Baked by ``scripts/bake_data.sh`` (step 1). Override
# with ``SEARCH_CITYNAV_RGBD_DIR``.
CITYNAV_NATIVE_RGBD_DIR = (
    Path(
        os.environ.get(
            "SEARCH_CITYNAV_RGBD_DIR",
            str(DATA_DIR / "rgbd_upstream"),
        )
    )
    .expanduser()
    .resolve()
)

# Per-block prebaked feature-graph tiles. Baked by ``worlds.bench.bake_osm_tiles``.
REPO_ROOT = Path(__file__).resolve().parents[2]
# THE tile bake, by name: the OSM-only prior (``tiles/citynav_2m_osmv3``,
# tags verbatim, ``source: osm`` on every row) baked through v1's graph
# builder so the edges, mask cache, and scene sidecars exist per block.
# Each block's ``_meta.json`` stamps ``bake.v1_graph.features_set_sha256``
# over the source rows, so a run can say which prior it flew.
DEFAULT_TILE_BAKE = "tiles/citynav_2m_osmv3_v1"
TILES_DIR = (
    Path(
        os.environ.get(
            "SEARCH_CITYNAV_TILES",
            str(REPO_ROOT / DEFAULT_TILE_BAKE),
        )
    )
    .expanduser()
    .resolve()
)

SPLIT_FILES: dict[str, str] = {
    # CityNav ships no test_seen split. Easy/medium/hard are difficulty tiers
    # within each test_unseen / val_* split, pre-partitioned by trajectory length.
    "train_seen": "citynav_train_seen.json",
    "val_seen": "citynav_val_seen.json",
    "val_seen_easy": "citynav_val_seen_easy.json",
    "val_seen_medium": "citynav_val_seen_medium.json",
    "val_seen_hard": "citynav_val_seen_hard.json",
    "val_unseen": "citynav_val_unseen.json",
    "val_unseen_easy": "citynav_val_unseen_easy.json",
    "val_unseen_medium": "citynav_val_unseen_medium.json",
    "val_unseen_hard": "citynav_val_unseen_hard.json",
    "test_unseen": "citynav_test_unseen.json",
    "test_unseen_easy": "citynav_test_unseen_easy.json",
    "test_unseen_medium": "citynav_test_unseen_medium.json",
    "test_unseen_hard": "citynav_test_unseen_hard.json",
}


# Mission sets the tree ships: the paper's four Stanford flights. Resolved
# before ``SPLITS_DIR`` so a set the repo owns needs no dataset root, and a
# ``<stem>.followups.json`` beside one carries the operator's second turn.
LOCAL_SPLITS: dict[str, Path] = {
    "stanford_paper": REPO_ROOT / "benchmarks" / "stanford" / "paper_flights.json",
    #: Candidate instructions measured before a paper row is chosen; never the paper's set.
    "stanford_paper_variants": REPO_ROOT / "benchmarks" / "stanford" / "paper_flights_variants.json",
}


def split_path(split: str) -> Path:
    if split in LOCAL_SPLITS:
        return LOCAL_SPLITS[split]
    if split not in SPLIT_FILES:
        known = sorted(SPLIT_FILES) + sorted(LOCAL_SPLITS)
        raise ValueError(f"Unknown split {split!r}. Known: {known}")
    return SPLITS_DIR / SPLIT_FILES[split]


def followups_path(split: str) -> Path:
    """The operator's second turn per episode id, beside the split."""
    p = split_path(split)
    return p.with_name(p.stem + ".followups.json")


def rgbd_png(map_name: str) -> Path:
    """Rasterized top-down semantic ortho for a SensatUrban block."""
    return RGBD_DIR / f"{map_name}.png"


def rgbd_tiff(map_name: str) -> Path:
    """Height-map (depth) ortho for a SensatUrban block."""
    return RGBD_DIR / f"{map_name}.tiff"


def tile_stem(map_name: str) -> str:
    """Stem path for the prebaked feature-graph sidecar (no suffix)."""
    return str(TILES_DIR / map_name)


# Healthy SensatUrban PLYs run ~30-90 MB; the corrupt stubs upstream
# rasterize.py blacklists are 3-4 MB. 10 MB cleanly separates the two
# (and admits cambridge_block_32 at ~37 MB, which the older 100 MB guard
# was silently rejecting).
_RAW_PLY_MIN_BYTES = 10_000_000

# Mirrors the hardcoded skip in upstream CityNav rasterize.py:97. Of these
# three, blocks 0 and 1 also fail the size guard (~3-4 MB), but block_34's
# PLY weighs in at ~38 MB so it would otherwise be admitted. Listing all
# three keeps the policy explicit and resilient to PLY-size drift.
_RAW_PLY_BLACKLIST = frozenset(
    {"cambridge_block_0", "cambridge_block_1", "cambridge_block_34"}
)


def raw_ply(map_name: str) -> Path | None:
    """Return the raw SensatUrban coloured PLY for ``map_name`` if one exists.

    CityNav's own demo videos render from these PLYs via Potree. Layout::

        $CITYNAV_ROOT/raw_ply/<block>.ply
        $CITYNAV_ROOT/raw_ply/<split>/<block>.ply
        $CITYNAV_ROOT/raw_ply_fast/<block>.ply

    Returns ``None`` when no complete file is on disk; partial ``.part``
    stubs (mid-download) are ignored by the size guard.
    """
    if map_name in _RAW_PLY_BLACKLIST:
        return None
    candidates = [
        CITYNAV_ROOT / "raw_ply" / f"{map_name}.ply",
        CITYNAV_ROOT / "raw_ply" / "train" / f"{map_name}.ply",
        CITYNAV_ROOT / "raw_ply" / "test" / f"{map_name}.ply",
        CITYNAV_ROOT / "raw_ply_fast" / f"{map_name}.ply",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > _RAW_PLY_MIN_BYTES:
            return p
    return None


def assert_available() -> None:
    """Fail loudly if the core CityNav JSONs aren't fetched.

    The rasterized RGBD tiles are optional for planning (the adapter falls
    back to an open-terrain grid when absent), but the stepwise runner in
    run_citynav.py needs them for observations. We only hard-require the
    splits + objects.json here; observation.py enforces RGBD presence
    lazily when loaded.
    """
    missing = [p for p in (SPLITS_DIR, OBJECTS_JSON) if not p.exists()]
    if missing:
        recipe = (
            f"CityNav data not found under {CITYNAV_ROOT}.\n"
            "Fetch and bake it:\n"
            "  scripts/fetch_upstream.sh   # CityNav splits + CityRefer + SensatUrban\n"
            "  scripts/bake_data.sh        # rasterize observations + bake tile graphs\n"
            "Override the root via CITYNAV_ROOT=<path>.\n\n"
            f"Missing: {', '.join(str(p) for p in missing)}"
        )
        raise FileNotFoundError(recipe)
