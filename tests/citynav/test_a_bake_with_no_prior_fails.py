"""A bake pointed at a directory with no prior fails and creates nothing.

``scripts/bake_stanford.sh`` on a clone (no ``tiles/roble``) exits 1 and
leaves no output directory, so a skipped bake never reads as a finished
one. A bake whose ``--out`` is its ``--src`` fails too, leaving the prior
as it was.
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


def test_an_out_that_is_the_src_exits_one_and_leaves_the_prior(tmp_path, caplog):
    import shutil

    from tests.conftest import PRIOR_DIR

    src = tmp_path / "prior"
    src.mkdir()
    for sidecar in ("meta", "features"):
        shutil.copy(PRIOR_DIR / f"birmingham_block_13_{sidecar}.json", src)
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    assert bake_osm_tiles.main(["--src", str(src), "--out", str(src / ".")]) == 1
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
    assert "--out is --src" in caplog.text
