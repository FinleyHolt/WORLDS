"""The bake treats a block as baked only when its graph is this code's schema.

A graph of another schema is refused when a run loads it, so the bake that
fixes it must not skip it as already baked: a re-run of the bake replaces
it, and a block already at this schema is left as it is (``--force``
re-bakes every block).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.citynav import bake_osm_tiles
from worlds.sws.graph import load_graph
from worlds.sws.graph.io import GRAPH_SCHEMA_VERSION

BLOCK = "birmingham_block_1"


def _prior(src: Path) -> None:
    src.mkdir(parents=True)
    rows = [
        {"building": "yes", "source": "osm", "cells": [[r, c] for r in range(4, 9) for c in range(4, 9)]},
        {"amenity": "parking", "source": "osm", "cells": [[r, c] for r in range(12, 18) for c in range(3, 10)]},
    ]
    (src / f"{BLOCK}_features.json").write_text(json.dumps({"prior": rows}))
    (src / f"{BLOCK}_meta.json").write_text(json.dumps({
        "grid_shape": [20, 20], "cell_size_m": 2.0,
        "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 40.0, "y_max": 40.0},
    }))


def _schema(npz: Path) -> int:
    with np.load(npz) as data:
        return int(data["schema_version"])


def test_a_rerun_of_the_bake_replaces_a_graph_of_another_schema(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    _prior(src)
    bake = ["--src", str(src), "--out", str(out)]
    assert bake_osm_tiles.main(bake) == 0
    npz = out / f"{BLOCK}_graph.npz"
    with np.load(npz, allow_pickle=True) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["schema_version"] = np.int32(GRAPH_SCHEMA_VERSION - 1)
    np.savez(npz, **arrays)
    with pytest.raises(ValueError, match="schema"):
        load_graph(str(out / BLOCK))

    assert bake_osm_tiles.main(bake) == 0
    assert _schema(npz) == GRAPH_SCHEMA_VERSION
    assert set(load_graph(str(out / BLOCK)).nodes)

    # At this schema, the block is baked: a re-run leaves it, --force re-bakes it.
    mtime = npz.stat().st_mtime_ns
    assert bake_osm_tiles.main(bake) == 0 and npz.stat().st_mtime_ns == mtime
    assert bake_osm_tiles.main([*bake, "--force"]) == 0 and npz.stat().st_mtime_ns != mtime
