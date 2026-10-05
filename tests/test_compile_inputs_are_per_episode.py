"""An episode's compile sees what it would see flown alone in its worker.

One compiler serves every episode a worker flies, so anything it keeps
between compiles reaches the next episode on the block: Inspect's answer
carries a drone-relative ``view_frame``, which a memo keyed by tool and
arguments served at the previous episode's pose, and the Stage-1 packet
carried the previous episode's bindings when its instruction recurred. Here
episode B runs once alone and once after episode A on the same block, same
instruction, from another pose; every model input B's compile builds must
match. Vacuity floor: B's Inspect answer carries a ``view_frame``, and A's
differs from it.
"""

from __future__ import annotations

import json

import worlds.search.reasoning.compiler as compiler_mod
from worlds.search.llm.tools import dispatch_tool
from worlds.search.protocol import CompilerInput, RobotPose
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.search.reasoning.reasoner_loop import Stage1Output
from worlds.sws.graph.model import MapObject, ObjectGraph

_TILE = "citynav::birmingham_block_1"
_INSTRUCTION = "the red car beside the tall building"


def _graph() -> ObjectGraph:
    node = MapObject(
        id="buildings_0", class_name="buildings", name="Tall House", tags={"building": "yes"},
        centroid=(25, 25), bbox=(20, 20, 30, 30), cell_count=121, orientation=None,
    )
    return ObjectGraph(nodes={"buildings_0": node}, edges={}, cell_size_m=2.0)


def _input(pose_xy: tuple[float, float]) -> CompilerInput:
    return CompilerInput(
        mission={"instruction": _INSTRUCTION}, scene=[], grid_shape=(50, 50), features={},
        tile_name=_TILE, graph=_graph(),
        robot_pose=RobotPose(x=pose_xy[0], y=pose_xy[1], z=120.0, yaw_deg=0.0, timestamp=0.0),
        tile_origin_xy=(0.0, 0.0), cell_size_m=2.0, step_idx=0, observation_backend="ortho",
    )


def _compile_inputs(monkeypatch, compiler: WorldsCompiler, pose_xy) -> list[dict]:
    seen: list[dict] = []

    def stage1(**kw):
        seen.append({"stage1": {k: kw[k] for k in sorted(kw) if k not in ("seed", "cancel_event")}})
        plan = {
            "target_noun": "car", "sam_concepts": ["car"],
            "anchors": [{"label": "a1", "name_or_concept": "tall building", "kind": "landmark"}],
        }
        return Stage1Output(plan=plan, reasoner=None, instruction=kw["instruction"])

    def stages_2_3(stage1, *, ctx, **_kw):
        seen.append({
            "inspect": json.loads(dispatch_tool(ctx, "get_feature_context", {"feature_id": "buildings_0"})),
            "find": json.loads(dispatch_tool(ctx, "search_features", {"category": "buildings"})),
        })
        raise RuntimeError("stub reasoner ends here")

    monkeypatch.setattr(compiler_mod, "run_stage1", stage1)
    monkeypatch.setattr(compiler_mod, "run_stages_2_3", stages_2_3)
    compiler.compile(_input(pose_xy))
    return seen


def _compiler() -> WorldsCompiler:
    return WorldsCompiler(model="inkling-small", vllm_url="http://unreachable.invalid",
                          api_key="x", n_reasoners=1, n_launch=1)


def test_an_episode_after_another_on_its_block_compiles_as_it_would_alone(monkeypatch):
    monkeypatch.delenv("SEARCH_STAGE2_KEEP_M", raising=False)
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    alone = _compile_inputs(monkeypatch, _compiler(), (90.0, 10.0))
    shared = _compiler()
    first = _compile_inputs(monkeypatch, shared, (10.0, 90.0))
    after = _compile_inputs(monkeypatch, shared, (90.0, 10.0))
    assert "view_frame" in alone[1]["inspect"]
    assert first[1]["inspect"]["view_frame"] != alone[1]["inspect"]["view_frame"]
    assert after == alone
