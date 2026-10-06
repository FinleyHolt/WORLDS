"""Where the CityNav harness reads its data, and what counts as arriving.

Every root that an environment variable can move is a function, resolved
when it is called, so the repo's ``.env`` counts once an entry point's
``main()`` has called :func:`load_env`; importing this module reads no
file. A relative value resolves against the repo root, wherever the command
starts, as ``scripts/bake_data.sh`` (which runs from the root) resolves it.
The variables:

- ``CITYNAV_ROOT``: the dataset root ``scripts/fetch_upstream.sh`` creates
  (``data/citynav/*.json``, ``data/cityrefer/*``, ``raw_ply/*``); default
  ``~/datasets/citynav``.
- ``SEARCH_CITYNAV_TILES``: the prebaked feature-graph tiles; default
  ``<repo>/tiles/citynav_2m_osmv3_v1``, baked by
  ``benchmarks.citynav.bake_osm_tiles`` from the tags-verbatim OSM prior.
- ``SEARCH_CITYNAV_RGBD_DIR``: the upstream-rasterized RGBD tiles; default
  ``$CITYNAV_ROOT/data/rgbd_upstream``, baked by ``scripts/bake_data.sh``.

Beside the paths, this module owns the bench's own scoring contract -- the
success criterion and the bake's content identity -- because those are
facts about the benchmark, not about the filesystem.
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
    """Refuse a tree that is no clone of the repository.

    The code finds ``configs/``, ``tiles/`` and ``.env`` beside its packages
    (:data:`REPO_ROOT`); a non-editable install puts the packages in
    site-packages, where none of them is, and every default path then names
    nothing. Each entry point asks this first.
    """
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


def objects_json() -> Path:
    """CityRefer's ``objects.json``: the scorer's answer key."""
    return citynav_root() / "data" / "cityrefer" / "objects.json"


def rgbd_dir() -> Path:
    """Upstream CityNav's prebaked 0.1 m/px nadir rasters, the source the
    ortho crop is built from (``scripts/bake_data.sh`` step 1)."""
    return _env_path("SEARCH_CITYNAV_RGBD_DIR", citynav_root() / "data" / "rgbd_upstream")


# THE tile bake, by name: the OSM-only prior (``tiles/citynav_2m_osmv3``,
# tags verbatim, ``source: osm`` on every row) baked through v1's graph
# builder so the edges, mask cache, and scene sidecars exist per block.
# Each block's ``_meta.json`` stamps ``bake.v1_graph.features_set_sha256``
# over the source rows, so a run can say which prior it flew.
DEFAULT_TILE_BAKE = "tiles/citynav_2m_osmv3_v1"


def tiles_dir() -> Path:
    """The per-block prebaked feature-graph tiles (``benchmarks.citynav.bake_osm_tiles``)."""
    return _env_path("SEARCH_CITYNAV_TILES", REPO_ROOT / DEFAULT_TILE_BAKE)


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
# Resolved before the dataset's splits so a set the repo owns needs no
# dataset root, and a ``<stem>.followups.json`` beside one carries the operator's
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
    return splits_dir() / SPLIT_FILES[split]


def followups_path(split: str) -> Path:
    """The operator's second turn per episode id, beside the split."""
    p = split_path(split)
    return p.with_name(p.stem + ".followups.json")


def tile_stem(map_name: str) -> str:
    """Stem path for the prebaked feature-graph sidecar (no suffix)."""
    return str(tiles_dir() / map_name)


def assert_available(split: str | None = None) -> None:
    """Fail loudly if the core CityNav JSONs aren't fetched: the ``split``'s
    file (the splits directory when none is named) and objects.json.
    ``scripts/fetch_upstream.sh`` creates the directories before it fetches
    anything, so the files themselves are what is asked for. The
    ``FileNotFoundError`` carries the recipe.

    The observation rasters under :func:`rgbd_dir` are required when the
    first frame is cropped (``worlds-bench --check`` probes them up front).
    """
    split_file = split_path(split) if split is not None else splits_dir()
    missing = [p for p in (split_file, objects_json()) if not p.exists()]
    if missing:
        recipe = (
            f"CityNav data not found under {citynav_root()}.\n"
            "Fetch and bake it:\n"
            "  scripts/fetch_upstream.sh   # CityNav splits + CityRefer + SensatUrban\n"
            "  scripts/bake_data.sh        # rasterize observations + bake tile graphs\n"
            "Override the root via CITYNAV_ROOT=<path>.\n\n"
            f"Missing: {', '.join(str(p) for p in missing)}"
        )
        raise FileNotFoundError(recipe)


#: The bake's provenance sidecar: per block, when, from where and at which
#: commit it was baked. Not content, so :func:`bake_sha256` skips it.
PROVENANCE_SIDECAR = "bake_provenance.json"


# WHAT COUNTS AS ARRIVING, for this benchmark. One value, and the only thing
# that decides which mask ``SR`` is a verdict under:
#
#   "ring"   within ``success_radius_m`` of the target point (CityNav, 20 m)
#
# READ IT AT CALL TIME (``paths.SUCCESS_CRITERION``): a ``from ... import``
# captures this value at import, so a later bench that rebinds the name would
# keep scoring the ring, silently and with the same signature.
SUCCESS_CRITERION = "ring"


def bake_sha256(bake_dir: Path | None = None) -> str | None:
    """Content identity of a tile bake: one hash over every file in it.

    Two bakes of the same block set live at the same path under the same name
    and pass every suffix check a manifest makes, and a run flown against the
    wrong one scores a different SR with nothing failing -- a retired bake once
    scored the same episodes 0.351 where the current one scored 0.169. A run
    stamps this so a later reader can say which bake produced the number
    instead of trusting a directory name.

    Whole-directory, which is sound only because the tile dir is IMMUTABLE
    during a run: the runner reads the bake's mask-cache sidecars and never
    writes one back. It used to, and the write moved the directory's content
    under the run reading it, so the manifest's hash and the reader's
    disagreed over an unchanged prior and every report said MISMATCH.

    Hashes names and bytes, so a renamed, added, or dropped file changes the
    result, and skips the bake's provenance sidecar (when, from where and at
    which commit it ran), so two bakes of one prior hash equal. Returns
    ``None`` when the directory does not exist -- an unhashable bake is an
    unknown one, never a passing one.
    """
    root = Path(bake_dir) if bake_dir is not None else tiles_dir()
    if not root.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        if rel == PROVENANCE_SIDECAR:
            continue
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
