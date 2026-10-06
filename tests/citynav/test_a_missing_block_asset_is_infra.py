"""A block whose bake or raster is missing never flies, and never scores.

An episode that cannot load its block (the meta, the graph, the ortho
raster) never got a fair run: the attempt is infra and re-queued, not a
``crashed`` zero. And the run refuses to start while any selected block is
incomplete, naming every missing piece, so a partial bake surfaces before
the first episode rather than as a run of infra rows. The block here is
baked by the repo's own baker from a tiny prior. Vacuity floor: the complete
block reports nothing, and each removed piece is named.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import Affine

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import episode_runner
from benchmarks.citynav import bake_osm_tiles
from benchmarks.citynav.run import cli
from benchmarks.citynav.run import block, episode_setup, perceive
from benchmarks.citynav.run import episode as rc
from worlds.search import SearchLoop

BLOCK = "birmingham_block_1"


def _bake(tmp_path: Path) -> tuple[Path, Path]:
    """One baked block and its two rasters, as ``scripts/bake_data.sh`` lays them out."""
    src, tiles, rgbd = tmp_path / "src", tmp_path / "tiles", tmp_path / "rgbd"
    for d in (src, tiles, rgbd):
        d.mkdir()
    rows = [
        {"building": "yes", "source": "osm", "cells": [[r, c] for r in range(4, 9) for c in range(4, 9)]},
        {"amenity": "parking", "source": "osm", "cells": [[r, c] for r in range(12, 18) for c in range(3, 10)]},
    ]
    (src / f"{BLOCK}_features.json").write_text(json.dumps({"prior": rows}))
    (src / f"{BLOCK}_meta.json").write_text(json.dumps({
        "grid_shape": [20, 20], "cell_size_m": 2.0,
        "bounds": {"x_min": 0.0, "y_min": 0.0, "x_max": 40.0, "y_max": 40.0},
    }))
    bake_osm_tiles.bake_block(BLOCK, src, tiles, set_sha="s")
    Image.fromarray(np.full((40, 40, 3), 90, np.uint8)).save(rgbd / f"{BLOCK}.png")
    with rasterio.open(rgbd / f"{BLOCK}.tif", "w", driver="GTiff", height=40, width=40, count=1,
                       dtype="float32", transform=Affine(1.0, 0.0, 0.0, 0.0, -1.0, 40.0)) as dst:
        dst.write(np.zeros((1, 40, 40), np.float32))
    return tiles, rgbd


#: Where the runner reads each block path, and where it calls each loader.
_TILE_STEM_READERS = (block, episode_setup)
_RGBD_DIR_READERS = (block, perceive)
_SITES = {"load_block_assets": episode_setup, "load_graph": episode_setup, "crop_observation": perceive}


def _point_at(monkeypatch, tiles: Path, rgbd: Path) -> None:
    for module in _TILE_STEM_READERS:
        monkeypatch.setattr(module, "tile_stem", lambda map_name: str(tiles / map_name))
    for module in _RGBD_DIR_READERS:
        monkeypatch.setattr(module, "rgbd_dir", lambda: rgbd)


def test_a_complete_block_reports_nothing_and_each_missing_piece_is_named(tmp_path, monkeypatch):
    tiles, rgbd = _bake(tmp_path)
    _point_at(monkeypatch, tiles, rgbd)
    assert rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True) == []

    for piece, name in (
        (tiles / f"{BLOCK}_mask_cache.npz", "mask cache"),
        (tiles / f"{BLOCK}_graph.npz", "graph"),
        (rgbd / f"{BLOCK}.tif", f"{BLOCK}.tif"),
        (tiles / f"{BLOCK}_meta.json", "meta"),
    ):
        piece.unlink()
        assert any(name in p for p in rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True)), name


def test_the_run_refuses_to_start_with_an_incomplete_block(tmp_path, monkeypatch, capsys, citynav_row):
    tiles, rgbd = _bake(tmp_path)
    _point_at(monkeypatch, tiles, rgbd)
    (tiles / f"{BLOCK}_graph.npz").unlink()
    monkeypatch.setattr(cli, "assert_available", lambda _split=None: None)
    monkeypatch.setattr(cli, "_selected", lambda *_a: [(0, citynav_row())])
    # The config's load exports its keys into the process env; this run
    # needs only its cell size.
    monkeypatch.setattr(cli, "load_config", lambda _path: SimpleNamespace(
        cell_size_m=2.0, perception_resume_mask_cache=True))

    def _no_discovery():
        raise AssertionError("the run discovered its serve before checking its blocks")

    monkeypatch.setattr(cli, "discover_and_install", _no_discovery)
    code = cli.main(["--out-dir", str(tmp_path / "out")])
    assert code == 1
    assert f"{BLOCK}: graph" in capsys.readouterr().out


@pytest.mark.parametrize("site", ["load_block_assets", "load_graph", "crop_observation"])
def test_a_block_that_cannot_load_is_an_infra_attempt(tmp_path, monkeypatch, site, replay_cfg, citynav_row, write_tour):
    tiles, rgbd = _bake(tmp_path)
    _point_at(monkeypatch, tiles, rgbd)
    workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [(0.0, 0.0)])

    def _missing(*_a, **_k):
        raise FileNotFoundError(f"[Errno 2] No such file: {site}")

    monkeypatch.setattr(_SITES[site], site, _missing)
    monkeypatch.setattr(episode_setup, "make_perception", lambda cfg: SimpleNamespace(
        concept_provider=SimpleNamespace(set_concepts=lambda c: None, freeze=lambda: None),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
    row, infra = episode_runner.run_episode(
        citynav_row(), replay_cfg, {BLOCK: [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=workdir,
    )
    assert row is None and infra == "BlockAssetError"
    assert not (tmp_path / _episodes.EPISODES_JSONL).exists()


def test_a_stale_mask_cache_is_rebuilt_not_refused(tmp_path, monkeypatch):
    """The episode rebuilds a sidecar that no longer matches the graph, so
    only a missing or unreadable one is a missing piece, and only when the
    config reads it."""
    import numpy as np

    tiles, rgbd = _bake(tmp_path)
    _point_at(monkeypatch, tiles, rgbd)
    sidecar = tiles / f"{BLOCK}_mask_cache.npz"
    data = dict(np.load(sidecar, allow_pickle=True))
    data["dilation_struct_hash"] = np.asarray("stale")
    np.savez_compressed(sidecar, **data)
    assert rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True) == []
    sidecar.unlink()
    assert any("mask cache" in p for p in rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=True))
    assert rc.block_asset_problems(BLOCK, 2.0, reads_mask_cache=False) == []


def test_a_truncated_graph_archive_is_an_infra_attempt(tmp_path, monkeypatch, replay_cfg, citynav_row):
    tiles, rgbd = _bake(tmp_path)
    _point_at(monkeypatch, tiles, rgbd)
    graph = tiles / f"{BLOCK}_graph.npz"
    graph.write_bytes(graph.read_bytes()[:100])
    monkeypatch.setattr(episode_setup, "make_perception", lambda cfg: SimpleNamespace(
        concept_provider=SimpleNamespace(set_concepts=lambda c: None, freeze=lambda: None),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    row, infra = episode_runner.run_episode(
        citynav_row(), replay_cfg, {BLOCK: [{}]}, SimpleNamespace(workdir=None), tmp_path,
        workdir=tmp_path / "citynav_20260101_000000_ep",
    )
    assert row is None and infra == "BlockAssetError"
