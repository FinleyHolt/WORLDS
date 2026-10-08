"""A run says loudly when its split file is not the one the paper drew from.

A selection is ``(seed, offset, limit)`` over the split file's rows, so a
different file selects different episodes under the same numbers and
nothing fails. The upstream ``test_unseen`` file's sha256 is pinned; the
manifest stamps the sha256 of the file a run read and the run warns when it
is not the pinned one, and ``--check`` fails on a mismatch. With the dataset present, the pinned file yields the
published selections: the shared 1,000 (seed 1234, offset 2656, limit
1000) and the full split.
"""

from __future__ import annotations

from types import SimpleNamespace

import hashlib
import json

import pytest

from benchmarks.citynav import episodes
from benchmarks.citynav import run_manifest as rm
from benchmarks.citynav.run import cli
from benchmarks.citynav import paths as citynav_paths
from benchmarks.citynav.dataset import load_split, parse_episode

#: ``selection_sha`` of the paper's two selections over ``test_unseen``.
SHARED_1000_SELECTION_SHA = "a428b6b795e8"
FULL_SPLIT_SELECTION_SHA = "187bf6654ca5"


def _another_split(tmp_path, monkeypatch):
    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    monkeypatch.setattr(citynav_paths, "split_path", lambda name: split)
    return split


def test_the_manifest_stamps_a_split_that_is_not_the_papers(tmp_path, monkeypatch):
    _another_split(tmp_path, monkeypatch)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    out = tmp_path / "run"
    out.mkdir()
    cfg = tmp_path / "citynav.yaml"
    cfg.write_text("max_steps: 200\n")
    said: list[str] = []
    rm.build_manifest(out_root=out, config_path=cfg, split="test_unseen", sample_seed=1234,
                      sample_offset=2656, limit=1000, episode_ids=[],
                      cfg=SimpleNamespace(policy="worlds"), log=said.append)
    inputs = json.loads((out / rm.MANIFEST_NAME).read_text())["inputs"]
    assert inputs["split_sha256"] == hashlib.sha256(b"[]").hexdigest()
    assert inputs["split_sha256"] != citynav_paths.UPSTREAM_SPLIT_SHA256["test_unseen"]
    assert any("NOT the split the paper drew from" in line for line in said)


def test_check_fails_on_a_split_that_is_not_the_papers(tmp_path, monkeypatch, capsys):
    _another_split(tmp_path, monkeypatch)
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])

    def offline():
        raise RuntimeError("offline")

    monkeypatch.setattr(cli, "discover_and_install", offline)
    assert cli._check(cli._parser().parse_args(["--config", "configs/citynav.yaml", "--out-dir", str(tmp_path / "run")])) == 1
    (line,) = [ln for ln in capsys.readouterr().out.splitlines() if " split " in ln]
    assert line.strip().startswith("FAIL")


@pytest.mark.skipif(
    not citynav_paths.split_path("test_unseen").is_file(),
    reason="the CityNav splits are not fetched (scripts/fetch_upstream.sh)",
)
def test_the_fetched_split_is_the_papers_and_yields_its_selections():
    path = citynav_paths.split_path("test_unseen")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == citynav_paths.UPSTREAM_SPLIT_SHA256["test_unseen"]
    rows = list(enumerate(load_split(path)))

    def sha(seed, offset, limit):
        picked = episodes.select_shard(rows, seed=seed, offset=offset, limit=limit)
        ids = [parse_episode(r, row_index=i).episode_id for i, r in picked]
        return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12], len(ids)

    assert sha(1234, 2656, 1000) == (SHARED_1000_SELECTION_SHA, 1000)
    assert sha(1234, 0, 0) == (FULL_SPLIT_SELECTION_SHA, 5311)


def test_a_missions_file_named_by_its_path_is_a_split(tmp_path):
    missions = tmp_path / "flights.json"
    missions.write_text("[]")
    assert citynav_paths.split_path(str(missions)) == missions.resolve()
    with pytest.raises(ValueError, match="Unknown split"):
        citynav_paths.split_path(str(tmp_path / "absent.json"))
