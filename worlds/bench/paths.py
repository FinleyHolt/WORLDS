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

#: sha256 of the split files the paper's selections were drawn from, as
#: upstream CityNav's ``scripts/download_data.sh`` fetches them. A selection
#: is ``(seed, offset, limit)`` over a file's rows, so the shared 1,000 and
#: the full split are the paper's episodes only over this file; the run
#: manifest stamps whether a run read it, and ``--check`` fails when not.
UPSTREAM_SPLIT_SHA256: dict[str, str] = {
    "test_unseen": "deabcd13164492b5c6aecdbb72490fd864c25d4169b3975c3cf8f90e3e73d66d",
}


# The mission set the tree ships: the paper's three Stanford field flights.
# Resolved before ``SPLITS_DIR`` so a set the repo owns needs no dataset
# root, and a ``<stem>.followups.json`` beside one carries the operator's
# second turn.
LOCAL_SPLITS: dict[str, Path] = {
    "stanford_paper": REPO_ROOT / "benchmarks" / "stanford" / "paper_flights.json",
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
