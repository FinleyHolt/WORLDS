"""A clean clone that is missing a piece is told which piece and how to fix it.

``scripts/fetch_upstream.sh`` creates ``$CITYNAV_ROOT/data/citynav`` before
anything is fetched, so the run asks for the split file itself, and a
missing one is named beside the recipe, with no traceback. ``--check``
names the variable to set when an endpoint fails, and says when there is no
``.env``. A relative path resolves against the repo root wherever the
command starts, as ``scripts/bake_data.sh`` resolves it (it runs from the
root): the flight entry points' default ``--config``, and a relative
``SEARCH_CITYNAV_TILES``. A tree with no ``configs/`` beside its packages is
no clone (a non-editable install) and is refused, naming the fix.
"""

from __future__ import annotations

import socket

import pytest

from benchmarks.citynav import paths
from benchmarks.citynav.run import cli

ENV_FILE = "." + "env"


@pytest.fixture
def fetched_root(tmp_path, monkeypatch):
    """A CITYNAV_ROOT as fetch_upstream.sh leaves it before the downloads:
    the directories, no files."""
    root = tmp_path / "citynav"
    (root / "data" / "citynav").mkdir(parents=True)
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setattr(cli, "load_env", lambda: None)
    return root


def test_a_missing_split_file_prints_the_recipe_not_a_traceback(fetched_root, tmp_path, capsys):
    assert cli.main(["--out-dir", str(tmp_path / "run")]) == 1
    err = capsys.readouterr().err
    assert "scripts/fetch_upstream.sh" in err
    assert str(fetched_root / "data" / "citynav" / "citynav_test_unseen.json") in err
    assert "Traceback" not in err and not (tmp_path / "run").exists()


def _closed_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.mark.parametrize("has_env", [False, True], ids=["no_env_file", "env_file"])
def test_check_names_the_variable_an_endpoint_failure_needs(fetched_root, tmp_path, monkeypatch, capsys,
                                                             has_env):
    clone = tmp_path / "clone"
    clone.mkdir()
    if has_env:
        (clone / ENV_FILE).write_text("")
    monkeypatch.setattr(cli, "REPO_ROOT", clone)
    monkeypatch.setenv("SAM_SERVER_URL", _closed_url())
    monkeypatch.setenv("SEARCH_REASONER_URL", _closed_url() + "/v1")
    assert cli.main(["--check"]) == 1
    lines = capsys.readouterr().out.splitlines()
    sam = next(line for line in lines if "FAIL" in line and " sam " in line)
    llm = next(line for line in lines if "FAIL" in line and " llm " in line)
    assert "SAM_SERVER_URL" in sam and "SEARCH_REASONER_URL" in llm
    for line in (sam, llm):
        assert (f"copy {ENV_FILE}.example to {ENV_FILE}" in line) is (not has_env)


def test_check_names_the_reasoner_url_only_for_a_failure_to_reach_it(fetched_root, monkeypatch, capsys):
    """A serve that answered and refused (an effort, a reply without
    reasoning) is no URL problem."""
    from worlds.llm.endpoint_spec import EndpointDiscoveryError

    def refused():
        raise EndpointDiscoveryError("POST http://x/v1/chat/completions refused the probe at "
                                     "reasoning_effort=0,6 (HTTP 400: bad effort)")

    monkeypatch.setenv("SAM_SERVER_URL", _closed_url())
    monkeypatch.setattr(cli, "discover_and_install", refused)
    assert cli.main(["--check"]) == 1
    llm = next(line for line in capsys.readouterr().out.splitlines() if "FAIL" in line and " llm " in line)
    assert "refused the probe" in llm and "SEARCH_REASONER_URL" not in llm


def test_a_relative_tiles_path_resolves_against_the_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", "tiles/citynav_2m_osmv3_v1")
    assert paths.tiles_dir() == (paths.REPO_ROOT / "tiles" / "citynav_2m_osmv3_v1").resolve()
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path / "elsewhere"))
    assert paths.tiles_dir() == (tmp_path / "elsewhere").resolve()


def test_the_flight_entry_points_default_their_config_to_the_repo(tmp_path, monkeypatch):
    import benchmarks.flight.stdio_server as stdio_server
    import benchmarks.flight.twin as twin

    monkeypatch.chdir(tmp_path)
    built: list[tuple] = []

    class Stop(Exception):
        pass

    def harness(config, out_root, split):
        built.append((config, out_root))
        raise Stop

    for module in (stdio_server, twin):
        monkeypatch.setattr(module, "load_env", lambda: None)
        monkeypatch.setattr(module, "FlightHarness", harness)
        with pytest.raises(Stop):
            module.main([])
    want = str(paths.REPO_ROOT / "configs" / "stanford.yaml")
    assert [config for config, _ in built] == [want, want]
    assert str(built[0][1]).startswith(str(paths.REPO_ROOT))


def test_a_tree_with_no_configs_is_no_clone_and_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli, "load_env", lambda: None)
    with pytest.raises(SystemExit, match="install editable from a clone"):
        cli.main(["--check"])


def test_check_fails_on_rasters_without_their_checksums(fetched_root, tmp_path, monkeypatch, capsys):
    """The manifest names the rasters by the ``SHA256SUMS`` step 1 writes
    beside them, and refuses a run without it; ``--check`` says so first,
    for the rasters of the blocks the split flies over."""
    import json

    from tests.citynav.conftest import _bench_row
    from tests.conftest import write_sha256sums

    (fetched_root / "data" / "citynav" / "citynav_test_unseen.json").write_text(
        json.dumps([_bench_row(0, block="1")]))
    monkeypatch.setattr(cli, "_block_problems", lambda indexed: [])
    tiles, rgbd = tmp_path / "tiles", tmp_path / "rgbd"
    tiles.mkdir()
    rgbd.mkdir()
    (tiles / "birmingham_block_1_features.json").write_bytes(b"features")
    (rgbd / "birmingham_block_1.png").write_bytes(b"png")
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiles))
    monkeypatch.setenv("SEARCH_CITYNAV_RGBD_DIR", str(rgbd))
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    monkeypatch.setattr(cli, "discover_and_install", lambda: (_ for _ in ()).throw(RuntimeError("offline")))

    def data_line() -> str:
        cli._check(cli._parser().parse_args(["--config", "configs/citynav.yaml", "--out-dir", str(tmp_path / "run")]))
        (line,) = [ln for ln in capsys.readouterr().out.splitlines() if " data " in ln]
        return line.strip()

    assert data_line().startswith("FAIL") and "SHA256SUMS" in data_line()
    (rgbd / "SHA256SUMS").write_text("0" * 64 + "  another.png\n")
    assert data_line().startswith("FAIL")
    write_sha256sums(rgbd)
    assert data_line().startswith("OK")


def test_check_runs_the_runs_own_block_checks_over_the_split(bench, tmp_path, monkeypatch, capsys):
    """``--check`` fails on what makes the run refuse: a block the split
    flies over that is the unbaked prior, or whose raster is missing, each
    named with its recipe."""
    import json
    import shutil

    from tests.conftest import PRIOR_DIR, write_sha256sums

    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    monkeypatch.setattr(cli, "discover_and_install", lambda: (_ for _ in ()).throw(RuntimeError("offline")))

    def data_lines() -> list[str]:
        """The data row and its continuation lines."""
        cli._check(cli._parser().parse_args(["--config", "configs/citynav.yaml", "--out-dir", str(tmp_path / "run")]))
        lines = capsys.readouterr().out.splitlines()
        start = next(i for i, ln in enumerate(lines) if " data " in ln)
        rows = [lines[start].strip()]
        for line in lines[start + 1:]:
            if not line.startswith(" " * 16):
                break
            rows.append(line.strip())
        return rows

    assert data_lines()[0].startswith("OK")

    baked = paths.tiles_dir()
    tiles = tmp_path / "tiles"
    shutil.copytree(baked, tiles)
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiles))
    for sidecar in ("meta", "features"):
        shutil.copy(PRIOR_DIR / f"birmingham_block_13_{sidecar}.json", tiles)
    lines = data_lines()
    assert lines[0].startswith("FAIL") and "birmingham_block_13: meta/features" in lines[0]
    assert "carries no bake.v1_features stamp (the prior, or a bake by another tree)" in lines[0]
    assert f"python -m benchmarks.citynav.bake_osm_tiles --out {tiles}" in "\n".join(lines)

    # Pointed at the prior itself, the recipe is the default bake, which
    # the bake does not refuse as an overwrite of its own --src.
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(PRIOR_DIR))
    lines = "\n".join(data_lines())
    assert lines.startswith("FAIL")
    assert f"--out {PRIOR_DIR}\n" not in lines + "\n"
    assert (f"python -m benchmarks.citynav.bake_osm_tiles --out {paths.REPO_ROOT / paths.DEFAULT_TILE_BAKE}, "
            "then point SEARCH_CITYNAV_TILES at it") in lines

    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(baked))
    split = bench.out.parent / "citynav" / "data" / "citynav" / "citynav_test_unseen.json"
    split.write_text(json.dumps([*bench.rows, bench.row(6, block="11")]))
    rgbd = tmp_path / "rgbd"
    shutil.copytree(paths.rgbd_dir(), rgbd)
    for suffix in (".png", ".tif"):
        (rgbd / f"birmingham_block_11{suffix}").unlink()
    write_sha256sums(rgbd)
    monkeypatch.setenv("SEARCH_CITYNAV_RGBD_DIR", str(rgbd))
    lines = data_lines()
    assert lines[0].startswith("FAIL") and "birmingham_block_11: raster birmingham_block_11.png" in lines[0]
    assert any("birmingham_block_11: raster birmingham_block_11.tif" in ln for ln in lines)
    assert "scripts/bake_data.sh (step 1" in "\n".join(lines)


def test_check_fails_on_a_raster_dir_it_cannot_write(tmp_path, monkeypatch, capsys):
    """Every worker would build its own ortho beside rasters it cannot
    write the shared one into."""
    tiles, rasters = tmp_path / "tiles", tmp_path / "rgbd"
    tiles.mkdir()
    rasters.mkdir()
    (tiles / "b_features.json").write_bytes(b"")
    (rasters / "b.png").write_bytes(b"")
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tiles))
    monkeypatch.setenv("SEARCH_CITYNAV_RGBD_DIR", str(rasters))
    for name, stub in (("assert_available", lambda split: None), ("load_split", lambda path: []),
                       ("ortho_raster_sums", lambda *a: {}), ("_block_problems", lambda flown: [])):
        monkeypatch.setattr(cli, name, stub)
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    monkeypatch.setattr(cli, "discover_and_install", lambda: None)

    def data_line() -> str:
        cli._check(cli._parser().parse_args(["--config", "configs/citynav.yaml", "--out-dir", str(tmp_path / "run")]))
        return next(ln for ln in capsys.readouterr().out.splitlines() if " data " in ln)

    assert data_line().strip().startswith("OK")
    rasters.chmod(0o555)
    try:
        line = data_line()
    finally:
        rasters.chmod(0o755)
    assert line.strip().startswith("FAIL") and "not writable" in line

    # The ortho cache is written under ``ortho/``: once it exists, its
    # writability is what counts, not the raster directory's.
    ortho = rasters / "ortho"
    ortho.mkdir()
    ortho.chmod(0o555)
    try:
        line = data_line()
    finally:
        ortho.chmod(0o755)
    assert line.strip().startswith("FAIL") and f"{ortho} is not writable" in line
    rasters.chmod(0o555)
    try:
        line = data_line()
    finally:
        rasters.chmod(0o755)
    assert line.strip().startswith("OK"), line
