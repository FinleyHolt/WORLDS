"""Where the CityNav harness reads its data, and what counts as arriving.

The dataset roots, the split table and the tile bake are resolved by
:mod:`worlds.bench.paths` and re-exported here, so the harness and the runner
read one set of paths. What this module OWNS is the bench's own scoring
contract -- the success criterion and the bake's content identity -- because
those are facts about the benchmark, not about the filesystem.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from worlds.bench.paths import (  # noqa: F401  (re-export)
    REPO_ROOT,
    SPLIT_FILES,
    assert_available,
    citynav_root,
    objects_json,
    rgbd_dir,
    split_path,
    splits_dir,
    tile_stem,
    tiles_dir,
)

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
    from worlds.bench.bake_osm_tiles import PROVENANCE_SIDECAR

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
