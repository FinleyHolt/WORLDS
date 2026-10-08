"""An episode's compile sees what it would see flown alone in its worker.

One compiler serves every episode a worker flies, so anything it keeps
between compiles would reach the next episode on the block: Inspect's
answer carries the object's place ``from_drone`` at this episode's pose,
and the Interpret packet carries this episode's bindings. Here episode B runs once alone and once after episode A on the same block, same
instruction, from another pose; every model input B's compile builds must
match. Vacuity floor: B's Inspect answer carries a ``from_drone``, and A's
differs from it.
"""

from __future__ import annotations

import json

import pytest

import worlds.search.reasoning.compiler as compiler_mod
from tests.conftest import run_tool
from worlds.search.protocol import CompilerInput, RobotPose
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.search.reasoning.interpret import InterpretOutput
from worlds.sws.graph import attach_mask_cache
from worlds.sws.graph.model import MapObject, ObjectGraph

_TILE = "citynav::birmingham_block_1"
_INSTRUCTION = "the red car beside the tall building"


def _graph() -> ObjectGraph:
    node = MapObject(
        id="buildings_0", class_name="buildings", name="Tall House", tags={"building": "yes"},
        centroid=(25, 25), bbox=(20, 20, 30, 30), cell_count=121, orientation=None,
    )
    graph = ObjectGraph(nodes={"buildings_0": node}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (50, 50))
    return graph


def _input(pose_xy: tuple[float, float]) -> CompilerInput:
    return CompilerInput(
        mission={"instruction": _INSTRUCTION}, grid_shape=(50, 50), start_altitude_m=120.0, features={},
        tile_name=_TILE, graph=_graph(),
        robot_pose=RobotPose(x=pose_xy[0], y=pose_xy[1], z=120.0, yaw_deg=0.0),
        tile_origin_xy=(0.0, 0.0), ortho_ground_z_m=0.0, cell_size_m=2.0, step_idx=0,
    )


def _compile_inputs(monkeypatch, compiler: WorldsCompiler, pose_xy) -> list[dict]:
    seen: list[dict] = []

    def interpret(**kw):
        seen.append({"interpret": {k: kw[k] for k in sorted(kw) if k not in ("seed", "cancel_event")}})
        plan = {
            "target_noun": "car", "sam_concepts": ["car"],
            "anchors": [{"name_or_concept": "tall building"}],
        }
        return InterpretOutput(plan=plan, reasoner=None)

    def ground_and_ask(interpreted, *, ctx, **_kw):
        seen.append({
            "inspect": json.loads(run_tool(ctx, "get_feature_context", {"feature_id": "buildings_0"})),
            "find": json.loads(run_tool(ctx, "search_features", {"category": "buildings"})),
        })
        raise ValueError("stub reasoner ends here on its own output")

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", ground_and_ask)
    compiler.compile(_input(pose_xy))
    return seen


def _compiler(workdir) -> WorldsCompiler:
    compiler = WorldsCompiler(model="inkling-small", vllm_url="http://unreachable.invalid",
                              api_key="x", launch_l=1)
    compiler.workdir = workdir
    return compiler


def test_an_episode_after_another_on_its_block_compiles_as_it_would_alone(monkeypatch, tmp_path):
    monkeypatch.delenv("SEARCH_KEEP_M", raising=False)
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    alone = _compile_inputs(monkeypatch, _compiler(tmp_path / "alone"), (90.0, 10.0))
    shared = _compiler(tmp_path / "shared")
    first = _compile_inputs(monkeypatch, shared, (10.0, 90.0))
    after = _compile_inputs(monkeypatch, shared, (90.0, 10.0))
    assert "from_drone" in alone[1]["inspect"]
    assert first[1]["inspect"]["from_drone"] != alone[1]["inspect"]["from_drone"]
    assert after == alone


def test_a_compile_with_nowhere_to_write_its_records_is_refused():
    with pytest.raises(RuntimeError, match="workdir is unset"):
        WorldsCompiler(model="m", vllm_url="http://unreachable.invalid", api_key="x").compile(
            _input((10.0, 10.0)))
