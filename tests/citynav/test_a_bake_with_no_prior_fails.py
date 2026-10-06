"""A bake pointed at a directory with no prior fails and creates nothing.

``scripts/bake_stanford.sh`` on a clone (no ``tiles/roble``) printed
"nothing to bake", exited 0 and left an empty output directory: a skipped
bake read as a finished one.
"""

from __future__ import annotations

from benchmarks.citynav import bake_osm_tiles


def test_a_src_without_features_exits_one_and_creates_no_output(tmp_path, caplog):
    src, out = tmp_path / "missing_prior", tmp_path / "out"
    assert bake_osm_tiles.main(["--src", str(src), "--out", str(out)]) == 1
    assert not out.exists()
    assert str(src) in caplog.text


def test_a_filter_no_block_matches_exits_one(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "birmingham_block_1_features.json").write_text("{}")
    assert bake_osm_tiles.main(["--src", str(src), "--out", str(out), "--filter", "cambridge"]) == 1
    assert not out.exists()
