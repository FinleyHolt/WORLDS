"""``bake: verified`` means the bake and every input the run was scored against match.

A run is scored against more than its bake: the split file decides which
episodes a ``(seed, offset, limit)`` names, the answer key places every
target, and the ortho rasters are what the sensor sees (named by the
checksums ``scripts/bake_data.sh`` step 1 writes beside them). The manifest
stamps each, and ``run_report`` verifies a run only when this checkout's copy of each
matches what the run stamped; a differing input is named, a missing one is
unknown, and a run that stamped none is unverified. Vacuity floor: the same
root verifies before any input is touched.
"""

from __future__ import annotations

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
    (bake / "birmingham_block_1_graph.npz").write_bytes(b"graph")
    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    answer_key = tmp_path / "objects.json"
    answer_key.write_text("{}")
    rasters = tmp_path / "rgbd"
    rasters.mkdir()
    (rasters / "birmingham_block_1.png").write_bytes(b"png")
    write_sha256sums(rasters)
    monkeypatch.setattr(citynav_paths, "tiles_dir", lambda: bake)
    monkeypatch.setattr(citynav_paths, "split_path", lambda _split: split)
    monkeypatch.setattr(citynav_paths, "objects_json", lambda: answer_key)
    monkeypatch.setattr(citynav_paths, "rgbd_dir", lambda: rasters)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    root = tmp_path / "run"
    root.mkdir()
    config = tmp_path / "citynav.yaml"
    config.write_text("max_steps: 200\n")
    rm.build_manifest(
        out_root=root, config_path=config, split="test_unseen", sample_seed=1234,
        sample_offset=0, limit=1, workers=1, episode_ids=["e"], log=lambda *_: None,
    )
    return root, split, answer_key, rasters


def test_a_run_verifies_when_every_input_matches(run_root):
    root, *_ = run_root
    line = bake_line(root)
    assert line.startswith("bake: verified ")
    assert line.endswith("split, answer key and 1 ortho rasters match")


@pytest.mark.parametrize("change, named", [
    (lambda split, key, rasters: key.write_text('{"moved": 1}'), "answer key"),
    (lambda split, key, rasters: split.write_text("[{}]"), "split"),
    (lambda split, key, rasters: ((rasters / "birmingham_block_1.png").write_bytes(b"png2"),
                                  write_sha256sums(rasters)), "ortho rasters"),
])
def test_a_differing_input_is_a_named_mismatch(run_root, change, named):
    root, split, key, rasters = run_root
    change(split, key, rasters)
    line = bake_line(root)
    assert line.startswith("bake: *** MISMATCH ***") and f"the {named} here differ" in line


def test_a_missing_input_is_unknown_and_an_unstamped_one_unverified(run_root):
    root, split, *_ = run_root
    split.unlink()
    assert bake_line(root).startswith("bake: UNKNOWN") and "split" in bake_line(root)
    manifest = json.loads((root / rm.MANIFEST_NAME).read_text())
    del manifest["inputs"]
    (root / rm.MANIFEST_NAME).write_text(json.dumps(manifest))
    assert bake_line(root) == "bake: UNVERIFIED (the run stamps no split, answer key, ortho rasters)"
