"""The repo-root ``.env`` reaches every path an entry point resolves.

``benchmarks.citynav.paths.load_env`` reads it, the shell wins over it, and the
roots are functions, so they resolve against what is set when they are asked.
No module loads the file as a side effect of being imported: an entry point's
``main()`` calls ``load_env`` first.
"""

from __future__ import annotations

import ast

from benchmarks.citynav import paths
from benchmarks.citynav.paths import REPO_ROOT

ROOT = REPO_ROOT
PACKAGES = ("worlds", "benchmarks", "baselines")


def _clear(monkeypatch, name: str) -> None:
    # setenv first so teardown removes whatever load_env sets.
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)


def test_the_env_file_sets_the_dataset_root(tmp_path, monkeypatch):
    root = tmp_path / "citynav"
    (tmp_path / ".env").write_text(f"CITYNAV_ROOT={root}\n")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    _clear(monkeypatch, "CITYNAV_ROOT")
    _clear(monkeypatch, "SEARCH_CITYNAV_RGBD_DIR")

    paths.load_env()

    root = root.resolve()
    assert paths.citynav_root() == root
    assert paths.objects_json() == root / "data" / "cityrefer" / "objects.json"
    assert paths.split_path("test_unseen").parent == root / "data" / "citynav"
    assert paths.rgbd_dir() == root / "data" / "rgbd_upstream"


def test_the_shell_wins_over_the_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"CITYNAV_ROOT={tmp_path / 'from_file'}\n")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("CITYNAV_ROOT", str(tmp_path / "from_shell"))

    paths.load_env()

    assert paths.citynav_root() == (tmp_path / "from_shell").resolve()


def _module_level_calls(tree: ast.Module):
    """Calls outside any function or class body."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def test_no_module_loads_the_env_file_on_import():
    loaders = {"load_dotenv", "load_env"}
    offenders = []
    for pkg in PACKAGES:
        for path in sorted((ROOT / pkg).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for call in _module_level_calls(tree):
                fn = call.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
                if name in loaders:
                    offenders.append(f"{path.relative_to(ROOT)}:{call.lineno}")
    assert not offenders, offenders
