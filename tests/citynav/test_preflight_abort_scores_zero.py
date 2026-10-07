"""An episode that aborts before takeoff scores SR, OSR and SPL of zero.

No plan survives the pre-flight compile, so nothing is committed and the
drone never flies. Its start pose here lies 10 m from the target, inside the
ring: zeroing only the ``*_to_goal`` keys left ``SR``, ``OSR`` and
``spl_pos`` -- the keys every reader scores -- at the start pose's hit. NE
stays the honest start-to-target distance. The compile the episode spent is
on the row like any other's: its wall and its tokens. Vacuity floor: the
row never flew and carries every key.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from benchmarks.citynav.run import episode as rc
from worlds.search import SearchLoop


def test_an_aborted_episode_scores_zero_inside_the_ring(
    tmp_path, monkeypatch, stub_block, replay_cfg, citynav_row,
):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    stub_block()
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: time.sleep(0.05))
    rec = rc._run_episode(citynav_row(), SimpleNamespace(workdir=tmp_path), replay_cfg, row_index=0)
    m = rec["metrics"]
    assert (m["SR"], m["OSR"], m["spl_pos"], m["sr_pred"]) == (0, 0, 0.0, 0)
    assert m["NE"] == 10.0 and m["steps_taken"] == 0
    assert rec["visited_xy"] == [[0.0, 0.0]] and rec["final_pos_xy"] == [0.0, 0.0]
    assert m["wall_s"] >= 0.05
    assert set(rec["llm_usage"]) >= {"requests", "prompt_tokens", "completion_tokens", "cancelled", "timed_out"}


def _abort(kind: str, monkeypatch, workdir) -> dict:
    """A real compile that ends in the abort ``kind``: every Reasoner fails
    on its own output at Interpret, or every one fails at Ground and Ask and
    the tour synthesis resolves no stop."""
    import worlds.search.reasoning.compiler as compiler_mod
    from worlds.search.protocol import CompilerInput, RobotPose
    from worlds.search.reasoning.reasoner_loop import InterpretOutput
    from worlds.sws.graph.model import ObjectGraph

    def own_output_fails(*_a, **_kw):
        raise ValueError("reasoner structured step produced non-JSON")

    if kind == "interpret_all_failed":
        monkeypatch.setattr(compiler_mod, "run_interpret", own_output_fails)
    else:
        monkeypatch.setattr(compiler_mod, "run_interpret", lambda **kw: InterpretOutput(
            plan={"target_noun": "car", "sam_concepts": ["car"], "anchors": []},
            reasoner=None, instruction=kw["instruction"]))
        monkeypatch.setattr(compiler_mod, "run_ground_and_ask", own_output_fails)
    compiler = compiler_mod.WorldsCompiler(model="m", vllm_url="http://127.0.0.1:9/v1",
                                           api_key="x", launch_l=3)
    compiler.workdir = workdir
    return compiler.compile(CompilerInput(
        mission={"instruction": "the red car"}, grid_shape=(10, 10), start_altitude_m=120.0, features={},
        tile_name="citynav::birmingham_block_1",
        graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0),
        robot_pose=RobotPose(x=5.0, y=5.0, z=120.0, yaw_deg=0.0),
        tile_origin_xy=(0.0, 0.0), ortho_ground_z_m=0.0, cell_size_m=2.0, step_idx=0,
    ))


@pytest.mark.parametrize("kind", ["interpret_all_failed", "no_resolvable_observation"])
def test_the_abort_names_why_the_compile_left_no_tour(kind, tmp_path, monkeypatch, caplog):
    """The pre-flight's no-tour reason is the compiler's own ``error_kind``,
    read off the result a real abort returns."""
    import logging

    from benchmarks.citynav.run import preflight

    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    result = _abort(kind, monkeypatch, tmp_path)
    assert result["error_kind"] == kind
    caplog.set_level(logging.ERROR, logger="benchmarks.citynav.run.preflight")
    loop = SimpleNamespace(update_compile=lambda **kw: result)
    state = SimpleNamespace(pose_xy=(5.0, 5.0), altitude_m=120.0, heading_deg=0.0)
    episode = SimpleNamespace(description="the red car", target_xy=(5.0, 15.0))
    tour, reason, lost = preflight.preflight_compile(
        search_loop=loop, state=state, episode=episode, freeze_concepts=lambda: None)
    assert not tour.viewpoints and reason == kind and lost == 0
    (line,) = [r.getMessage() for r in caplog.records if "no tour stops" in r.getMessage()]
    assert f"reason={kind}" in line and "launch_l=3" in line


def test_the_compile_summary_names_only_what_the_result_carries():
    """A receipt carries the target noun, not clauses: the summary line
    tallies none."""
    from benchmarks.citynav.run import preflight

    result = {"receipt": {"target_noun": "car"},
              "ensemble": {"launch_l": 5, "alive_rids": [0, 2, 3], "broken_rids": [1]}}
    state = SimpleNamespace(pose_xy=(0.0, 0.0))
    line = preflight._summarize_turn(result=result, state=state, target_xy=(30.0, 40.0))
    assert line == ("dist_target=50m target='car' reasoners=3/5 alive=[0, 2, 3] broken=[1]")
