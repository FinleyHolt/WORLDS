"""A clean clone that is missing a piece is told which piece and how to fix it.

``scripts/fetch_upstream.sh`` creates ``$CITYNAV_ROOT/data/citynav`` before
anything is fetched, so a check that only asked for the directory let a
missing split file end in a bare traceback; the run now names the split
file and the answer key it needs and prints only the recipe. ``--check``
names the variable to set when an endpoint fails, and says when there is no
``.env``. A relative path resolves against the repo root wherever the
command starts, as ``scripts/bake_data.sh`` resolves it (it runs from the
root): the flight entry points' default ``--config``, and a relative
``SEARCH_CITYNAV_TILES``. A tree with no ``configs/`` beside its packages is
no clone (a non-editable install) and is refused, naming the fix.
"""

from __future__ import annotations

import json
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
    (root / "data" / "cityrefer").mkdir(parents=True)
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setattr(cli, "load_env", lambda: None)
    return root


def test_a_missing_split_file_prints_the_recipe_not_a_traceback(fetched_root, tmp_path, capsys):
    (fetched_root / "data" / "cityrefer" / "objects.json").write_text("{}")
    assert cli.main(["--out-dir", str(tmp_path / "run")]) == 1
    err = capsys.readouterr().err
    assert "scripts/fetch_upstream.sh" in err
    assert str(fetched_root / "data" / "citynav" / "citynav_test_unseen.json") in err
    assert "Traceback" not in err and not (tmp_path / "run").exists()


def test_a_missing_answer_key_is_named(fetched_root, tmp_path, capsys):
    (fetched_root / "data" / "citynav" / "citynav_test_unseen.json").write_text(json.dumps([]))
    assert cli.main(["--out-dir", str(tmp_path / "run")]) == 1
    err = capsys.readouterr().err
    missing = err.split("Missing:", 1)[1]
    assert str(fetched_root / "data" / "cityrefer" / "objects.json") in missing
    assert "citynav_test_unseen.json" not in missing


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
