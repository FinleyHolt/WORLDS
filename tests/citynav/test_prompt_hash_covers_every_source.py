"""The manifest's prompt hash covers every source file that can shape a prompt.

Prompts are assembled by code, so the hash is over source files, and a
hand-kept list missed some that reach the model (the compiler's tile
summary, the concept union, a baseline's mark renderer and scene graph).
The rule is the simplest one that cannot miss: every ``.py`` under
``worlds/`` for the engine, and every ``.py`` under ``baselines/<policy>/``
plus the seam for a baseline. Vacuity floor: the files the list missed are
named, and an edit to one of them moves the hash.
"""

from __future__ import annotations

import shutil

import pytest

from benchmarks.citynav import paths
from benchmarks.citynav import run_manifest as rm


@pytest.mark.parametrize("policy, named", [
    ("worlds", ("worlds/search/reasoning/compiler.py", "worlds/search/reasoning/concept_union.py",
                "worlds/search/reasoning/judge.py")),
    ("visa", ("baselines/visa/som.py", "baselines/visa/prompts.py", "baselines/seam.py")),
    ("geonav", ("baselines/geonav/scene_graph.py", "baselines/geonav/cognitive_map.py",
                "baselines/seam.py")),
])
def test_every_source_under_the_policy_is_hashed(policy, named):
    sources = rm.prompt_sources(policy)
    assert set(named) <= set(sources)
    assert all((paths.REPO_ROOT / rel).is_file() for rel in sources)
    root = "worlds/" if policy == "worlds" else f"baselines/{policy}/"
    on_disk = {p.relative_to(paths.REPO_ROOT).as_posix()
               for p in (paths.REPO_ROOT / root).rglob("*.py")}
    assert on_disk <= set(sources)


def test_an_edit_to_the_compiler_moves_the_hash(tmp_path, monkeypatch):
    copy = tmp_path / "repo"
    shutil.copytree(paths.REPO_ROOT / "worlds", copy / "worlds",
                    ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(paths, "REPO_ROOT", copy)
    before = rm.prompt_sha256("nadir", "worlds")
    compiler = copy / "worlds" / "search" / "reasoning" / "compiler.py"
    compiler.write_text(compiler.read_text() + "\n# a changed tile summary\n")
    assert rm.prompt_sha256("nadir", "worlds") != before
