"""The manifest's prompt hash covers every source file that can shape a prompt.

Prompts are assembled by code, so the hash is over source files, and a
hand-kept list missed some that reach the model (the compiler's tile
summary, the concept union, a baseline's mark renderer and scene graph).
The rule is the simplest one that cannot miss: every ``.py`` under
``worlds/`` for the engine, every ``.py`` under ``baselines/<policy>/`` plus
the seam and the method trees it serves through for a baseline, and for
both the harness modules that decide the model's inputs. Nothing under
``worlds/`` imports the harness (``tests/test_the_layers_import_downward.py``),
so every served text is built inside the hashed trees; and every harness
module that hands the method or the transport a model's input is one of the
hashed harness modules. Vacuity floor: the files the list missed are named,
the scan finds the runner, the flight harness and the seam, and an edit to a
hashed file moves the hash.
"""

from __future__ import annotations

import ast
import shutil

import pytest

from benchmarks.citynav import paths
from benchmarks.citynav import run_manifest as rm

#: The calls through which a harness module hands a model its inputs: the
#: method's entry points that compile, examine, round and judge, and the
#: transport and message builders a baseline posts through.
MODEL_INPUT_CALLS = frozenset({
    "WorldsCompiler", "SearchLoop", "update_compile", "update_compile_delta",
    "update_perception", "advance_at_stop_prep", "advance_at_stop_reasoner_for_rid",
    "judge_tour_end", "chat_completions_raw", "build_vision_user_content",
})


@pytest.mark.parametrize("policy, named", [
    ("worlds", ("worlds/search/reasoning/compiler.py", "worlds/search/reasoning/concept_union.py",
                "worlds/search/reasoning/judge.py")),
    ("visa", ("baselines/visa/som.py", "baselines/visa/prompts.py", "baselines/seam.py",
              "worlds/llm/vlm.py", "worlds/perception/observation.py")),
    ("geonav", ("baselines/geonav/scene_graph.py", "baselines/geonav/cognitive_map.py",
                "baselines/seam.py", "worlds/llm/http.py")),
])
def test_every_source_under_the_policy_is_hashed(policy, named):
    sources = rm.prompt_sources(policy)
    assert set(named) <= set(sources)
    assert set(rm.HARNESS_PROMPT_SOURCES) <= set(sources)
    assert all((paths.REPO_ROOT / rel).is_file() for rel in sources)
    roots = ["worlds/"] if policy == "worlds" else [f"baselines/{policy}/", *(f"{t}/" for t in rm.SUBSTRATE_TREES)]
    on_disk = {p.relative_to(paths.REPO_ROOT).as_posix()
               for root in roots for p in (paths.REPO_ROOT / root).rglob("*.py")}
    assert on_disk <= set(sources)


def _hands_a_model_its_inputs(path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(
        isinstance(node, ast.Call)
        and getattr(node.func, "attr", getattr(node.func, "id", None)) in MODEL_INPUT_CALLS
        for node in ast.walk(tree)
    )


def test_every_harness_module_that_feeds_a_model_is_hashed():
    hashed = {rel for policy in ("worlds", "visa", "geonav") for rel in rm.prompt_sources(policy)}
    feeders = {
        p.relative_to(paths.REPO_ROOT).as_posix()
        for top in ("benchmarks", "baselines")
        for p in (paths.REPO_ROOT / top).rglob("*.py")
        if _hands_a_model_its_inputs(p)
    }
    assert {"benchmarks/citynav/run/preflight.py", "benchmarks/citynav/run/stop_round.py",
            "benchmarks/flight/harness.py", "baselines/seam.py"} <= feeders
    assert feeders <= hashed, sorted(feeders - hashed)


def test_an_edit_to_the_compiler_moves_the_hash(tmp_path, monkeypatch):
    copy = tmp_path / "repo"
    shutil.copytree(paths.REPO_ROOT / "worlds", copy / "worlds",
                    ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(paths, "REPO_ROOT", copy)
    before = rm.prompt_sha256("nadir", "worlds")
    compiler = copy / "worlds" / "search" / "reasoning" / "compiler.py"
    compiler.write_text(compiler.read_text() + "\n# a changed tile summary\n")
    assert rm.prompt_sha256("nadir", "worlds") != before


def test_an_edit_to_the_runner_moves_the_hash(tmp_path, monkeypatch):
    copy = tmp_path / "repo"
    for rel in rm.HARNESS_PROMPT_SOURCES:
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(paths.REPO_ROOT / rel, copy / rel)
    (copy / "worlds").mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", copy)
    before = rm.prompt_sha256("nadir", "worlds")
    runner = copy / "benchmarks" / "citynav" / "run" / "episode.py"
    runner.write_text(runner.read_text() + "\n# a changed stop order\n")
    assert rm.prompt_sha256("nadir", "worlds") != before
