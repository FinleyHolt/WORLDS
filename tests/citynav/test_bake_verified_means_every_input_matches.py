"""``bake: verified`` means the bake and every input the run was scored against match.

A run is scored against more than its bake: the split file decides which
episodes a ``(seed, offset, limit)`` names and places their targets, and the
ortho rasters are what the sensor sees (named by the checksums
``scripts/bake_data.sh`` step 1 writes beside them). The manifest
stamps each, and ``run_report`` verifies a run only when this checkout's copy of each
matches what the run stamped; a differing input is named, a missing one is
unknown, and a run that stamped none is unverified. Vacuity floor: the same
root verifies before any input is touched.
"""

from __future__ import annotations

from types import SimpleNamespace

import hashlib
import json

import pytest

from benchmarks.citynav import paths as citynav_paths
from benchmarks.citynav import run_manifest as rm
from benchmarks.citynav.analysis.run_report import bake_line
from tests.conftest import write_sha256sums


@pytest.fixture
def run_root(tmp_path, monkeypatch):
    """A run root whose manifest the real writer stamped against local inputs."""
    bake = tmp_path / "bake_under_test"
    bake.mkdir()
    (bake / "birmingham_block_1_features.json").write_bytes(b"features")
    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    rasters = tmp_path / "rgbd"
    rasters.mkdir()
    (rasters / "birmingham_block_1.png").write_bytes(b"png")
    write_sha256sums(rasters)
    monkeypatch.setattr(citynav_paths, "tiles_dir", lambda: bake)
    monkeypatch.setattr(citynav_paths, "split_path", lambda _split: split)
    monkeypatch.setattr(citynav_paths, "rgbd_dir", lambda: rasters)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    root = tmp_path / "run"
    root.mkdir()
    config = tmp_path / "citynav.yaml"
    config.write_text("max_steps: 200\n")
    rm.build_manifest(
        out_root=root, config_path=config, split="test_unseen", sample_seed=1234,
        sample_offset=0, limit=1, episode_ids=["birmingham_block_1::1#0"],
        cfg=SimpleNamespace(policy="worlds"), log=lambda *_: None,
    )
    return root, split, rasters


def test_a_run_verifies_when_every_input_matches(run_root, monkeypatch):
    root, split, _ = run_root
    monkeypatch.setitem(citynav_paths.UPSTREAM_SPLIT_SHA256, "test_unseen",
                        hashlib.sha256(split.read_bytes()).hexdigest())
    line = bake_line(root)
    assert line.startswith("bake: verified ")
    assert line.endswith("split and 1 ortho rasters' SHA256SUMS entries match")


def test_a_verified_run_on_a_split_that_is_not_the_papers_says_so(run_root):
    """``verified`` compares the run with the files here; whether its split
    is the one the paper drew from is a second question, answered beside."""
    root, *_ = run_root
    line = bake_line(root)
    assert line.startswith("bake: verified ")
    assert line.endswith("split and 1 ortho rasters' SHA256SUMS entries match; the split is NOT the paper's")


@pytest.mark.parametrize("change, named", [
    (lambda split, rasters: split.write_text("[{}]"), "split"),
    (lambda split, rasters: ((rasters / "birmingham_block_1.png").write_bytes(b"png2"),
                             write_sha256sums(rasters)), "ortho rasters"),
])
def test_a_differing_input_is_a_named_mismatch(run_root, change, named):
    root, split, rasters = run_root
    change(split, rasters)
    line = bake_line(root)
    verb = "differs" if named == "split" else "differ"
    assert line.startswith("bake: *** MISMATCH ***") and f"the {named} here {verb} from" in line


def test_both_differing_inputs_are_named_in_one_sentence(run_root):
    root, split, rasters = run_root
    split.write_text("[{}]")
    (rasters / "birmingham_block_1.png").write_bytes(b"png2")
    write_sha256sums(rasters)
    assert "the split and ortho rasters here differ from the run's" in bake_line(root)


def test_a_missing_input_is_unknown_and_an_unstamped_one_unverified(run_root):
    root, split, *_ = run_root
    split.unlink()
    assert bake_line(root).startswith("bake: UNKNOWN") and "split" in bake_line(root)
    manifest = json.loads((root / rm.MANIFEST_NAME).read_text())
    del manifest["inputs"]
    (root / rm.MANIFEST_NAME).write_text(json.dumps(manifest))
    assert bake_line(root) == "bake: UNVERIFIED (the run stamps no split, ortho rasters)"


def test_a_differing_split_is_a_mismatch_even_with_the_rasters_missing(run_root):
    root, split, rasters = run_root
    split.write_text("[{}]")
    (rasters / "SHA256SUMS").unlink()
    line = bake_line(root)
    assert line.startswith("bake: *** MISMATCH ***") and "the split here differs" in line, line


def test_a_missing_input_names_only_where_it_was_looked_for(run_root):
    root, split, rasters = run_root
    (rasters / "SHA256SUMS").unlink()
    line = bake_line(root)
    assert line.startswith("bake: UNKNOWN") and f"no local ortho rasters to check under {rasters})" in line, line
    assert str(split) not in line
