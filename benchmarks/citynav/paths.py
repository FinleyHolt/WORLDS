"""Where the CityNav harness reads its data, and which data the paper read.

Every root an environment variable can move is a function resolved when
called, so the repo's ``.env`` counts once ``main()`` has called
:func:`load_env`. A relative value resolves against the repo root. The
variables:

- ``CITYNAV_ROOT``: the dataset root ``scripts/fetch_upstream.sh`` creates
  (``data/citynav/*.json``, ``raw_ply/*``); default ``~/datasets/citynav``.
- ``SEARCH_CITYNAV_TILES``: the baked feature tiles; default
  ``<repo>/tiles/citynav_2m_osmv3_v1``, baked by
  ``benchmarks.citynav.bake_osm_tiles`` from the tags-verbatim OSM prior.
- ``SEARCH_CITYNAV_RGBD_DIR``: the upstream-rasterized RGBD tiles; default
  ``$CITYNAV_ROOT/data/rgbd_upstream``, baked by ``scripts/bake_data.sh``.

It also owns the bake's content identity (:func:`bake_sha256`).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env() -> None:
    """Load the repo-root ``.env`` into the environment; a variable the shell
    already set wins. Each entry point calls this first in its ``main()``."""
    load_dotenv(REPO_ROOT / ".env", override=False)


def _env_path(name: str, default: Path) -> Path:
    """``$name`` as a path, else ``default``; a relative one is the repo
    root's, never the working directory's."""
    path = Path(os.environ.get(name) or str(default)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def require_checkout() -> None:
    """Refuse a tree that is no clone of the repository: the code finds
    ``configs/``, ``tiles/`` and ``.env`` beside its packages, which a
    non-editable install leaves behind."""
    if not (REPO_ROOT / "configs").is_dir():
        raise SystemExit(
            f"{REPO_ROOT} holds no configs/: this is not a clone of the repository (a "
            "non-editable install puts the packages where configs/, tiles/ and .env are not), so "
            "install editable from a clone: git clone --recursive "
            "https://github.com/FinleyHolt/WORLDS.git && cd WORLDS && "
            "pip install -e . --no-deps --no-build-isolation"
        )


def citynav_root() -> Path:
    """The dataset root, ``$CITYNAV_ROOT``."""
    return _env_path("CITYNAV_ROOT", Path.home() / "datasets" / "citynav")


def splits_dir() -> Path:
    """The episode splits, in the canonical CityNav layout."""
    return citynav_root() / "data" / "citynav"


def rgbd_dir() -> Path:
    """Upstream CityNav's prebaked 0.1 m/px nadir rasters, the source the
    ortho crop is built from (``scripts/bake_data.sh`` step 1)."""
    return _env_path("SEARCH_CITYNAV_RGBD_DIR", citynav_root() / "data" / "rgbd_upstream")


# THE tile bake: the OSM-only prior (``tiles/citynav_2m_osmv3``, tags
# verbatim), each block's rows grouped by category.
DEFAULT_TILE_BAKE = "tiles/citynav_2m_osmv3_v1"


def tiles_dir() -> Path:
    """The per-block baked tiles (``benchmarks.citynav.bake_osm_tiles``)."""
    return _env_path("SEARCH_CITYNAV_TILES", REPO_ROOT / DEFAULT_TILE_BAKE)


#: The CityNav split files a run can select from: the paper's runs read
#: ``test_unseen`` alone.
SPLIT_FILES: dict[str, str] = {
    "test_unseen": "citynav_test_unseen.json",
}

#: sha256 of the split files the paper's selections were drawn from, as
#: upstream CityNav's ``scripts/download_data.sh`` fetches them: a
#: ``(seed, offset, limit)`` names the paper's episodes only over this file.
UPSTREAM_SPLIT_SHA256: dict[str, str] = {
    "test_unseen": "deabcd13164492b5c6aecdbb72490fd864c25d4169b3975c3cf8f90e3e73d66d",
}


# The mission set the tree ships: the paper's three Stanford field flights.
LOCAL_SPLITS: dict[str, Path] = {
    "stanford_paper": REPO_ROOT / "benchmarks" / "stanford" / "paper_flights.json",
}


def split_path(split: str) -> Path:
    """The file a split name reads; a path to an existing ``.json`` file is
    a split of its own (a missions file)."""
    if split.endswith(".json") and Path(split).is_file():
        return Path(split).resolve()
    if split in LOCAL_SPLITS:
        return LOCAL_SPLITS[split]
    if split not in SPLIT_FILES:
        known = sorted(SPLIT_FILES) + sorted(LOCAL_SPLITS)
        raise ValueError(f"Unknown split {split!r}. Known: {known}")
    return splits_dir() / SPLIT_FILES[split]


def tile_stem(map_name: str) -> str:
    """Stem path of a block's baked sidecars (no suffix)."""
    return str(tiles_dir() / map_name)


def assert_available(split: str) -> None:
    """Raise ``FileNotFoundError``, with the fetch recipe, when the
    ``split``'s file is not fetched."""
    split_file = split_path(split)
    if not split_file.exists():
        raise FileNotFoundError(
            f"CityNav data not found under {citynav_root()}.\n"
            "Fetch and bake it:\n"
            "  scripts/fetch_upstream.sh   # CityNav splits + SensatUrban\n"
            "  scripts/bake_data.sh        # rasterize observations + bake the block features\n"
            "Override the root via CITYNAV_ROOT=<path>.\n\n"
            f"Missing: {split_file}"
        )


#: The bake's provenance sidecar: per block, when, from where and at which
#: commit it was baked. Not content, so :func:`bake_sha256` skips it.
PROVENANCE_SIDECAR = "bake_provenance.json"

#: The per-block files the bake writes, the content :func:`bake_sha256` hashes.
BAKE_OUTPUT_SUFFIXES = ("_features.json", "_meta.json")


def bake_sha256(bake_dir: Path) -> str | None:
    """Content identity of a tile bake: one hash over the name and bytes of
    every per-block file the bake writes (:data:`BAKE_OUTPUT_SUFFIXES`), so
    neither :data:`PROVENANCE_SIDECAR` nor any other file in the directory
    counts; ``None`` when the directory does not exist. Two bakes of one name
    score differently, so a run stamps this rather than trust the name. Sound
    because the runner never writes into the bake.
    """
    root = Path(bake_dir)
    if not root.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(BAKE_OUTPUT_SUFFIXES)):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
