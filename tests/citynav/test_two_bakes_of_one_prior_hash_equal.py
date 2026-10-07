"""Two bakes of the same prior carry the same content hash.

``bake_sha256`` is a run's proof of which bake it flew, so it must be a
function of the bake's content alone. When and from where a bake ran, and
at which commit, are provenance: they live in ``bake_provenance.json``,
which the hash skips, and every other file is written the same way from
the same prior. Two bakes here differ in all three stamps and in the wall
clock. Vacuity floor: their provenance sidecars really differ, and the
content they hash is the same blocks. A file the bake does not write, such
as one an older bake left in the directory, is not part of the identity.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from benchmarks.citynav import paths
from benchmarks.citynav import bake_osm_tiles

BLOCK = "birmingham_block_1"


def _prior(src: Path) -> None:
    src.mkdir(parents=True)
    rows = [
        {"building": "yes", "source": "osm", "cells": [[r, c] for r in range(4, 9) for c in range(4, 9)]},
        {"amenity": "parking", "source": "osm", "cells": [[r, c] for r in range(12, 18) for c in range(3, 10)]},
        {"highway": "residential", "source": "osm", "cells": [[10, c] for c in range(0, 20)]},
    ]
    (src / f"{BLOCK}_features.json").write_text(json.dumps({"prior": rows}))
    (src / f"{BLOCK}_meta.json").write_text(json.dumps({
        "grid_shape": [20, 20], "cell_size_m": 2.0,
        "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 40.0, "y_max": 40.0},
    }))


def test_two_bakes_at_different_times_hash_equal(tmp_path, monkeypatch):
    _prior(tmp_path / "a" / "src")
    shutil.copytree(tmp_path / "a" / "src", tmp_path / "b" / "elsewhere")
    real_time = time.time

    monkeypatch.setattr(bake_osm_tiles, "_git_sha", lambda: "1111111")
    assert bake_osm_tiles.main(["--src", str(tmp_path / "a" / "src"), "--out", str(tmp_path / "a" / "out")]) == 0
    monkeypatch.setattr(bake_osm_tiles, "_git_sha", lambda: "2222222")
    monkeypatch.setattr(time, "time", lambda: real_time() + 86_400.0)
    assert bake_osm_tiles.main(["--src", str(tmp_path / "b" / "elsewhere"), "--out", str(tmp_path / "b" / "out")]) == 0
    monkeypatch.setattr(time, "time", real_time)

    a, b = tmp_path / "a" / "out", tmp_path / "b" / "out"
    assert paths.bake_sha256(a) == paths.bake_sha256(b)
    prov_a = json.loads((a / "bake_provenance.json").read_text())
    prov_b = json.loads((b / "bake_provenance.json").read_text())
    for key in ("source_dir", "baked_at_utc", "bake_git_sha"):
        assert prov_a["blocks"][BLOCK][key] != prov_b["blocks"][BLOCK][key], key
    meta = (a / f"{BLOCK}_meta.json").read_text()
    assert not any(key in meta for key in ("source_dir", "baked_at_utc", "bake_git_sha"))
    assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir())
    assert len(list(a.iterdir())) == 3


def test_a_file_the_bake_does_not_write_leaves_the_hash_unchanged(tmp_path):
    _prior(tmp_path / "src")
    out = tmp_path / "out"
    assert bake_osm_tiles.main(["--src", str(tmp_path / "src"), "--out", str(out)]) == 0
    before = paths.bake_sha256(out)
    (out / "bake.json").write_text("{}")
    assert paths.bake_sha256(out) == before
    (out / f"{BLOCK}_meta.json").write_text("{}")
    assert paths.bake_sha256(out) != before
