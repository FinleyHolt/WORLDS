"""A second-pass request that adds no stop goes straight to the forced Judge.

The extension-allowed schema lets the Judge request a second pass with an
empty list, or name objects the graph does not place. Such a request adds
no stop, so another pass would fly nothing: the Judge is asked again at
once with its extensions spent, and its commit lands in the sweep, before
the replay, so the replay flies the commit leg. The request itself keeps
the candidate the Judge named beside it. Vacuity floor: the first answer
really was a request (its pass record says so) and the second a commit.
"""

from __future__ import annotations

import json
import types

import pytest

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.bench import run_citynav as rc
from worlds.bench.feature_tour import TourViewpoint
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _loop() -> SearchLoop:
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9, orientation=None)
    graph = ObjectGraph(nodes={"buildings_1": node}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(judge_max_extensions=2), world, tile_origin_xy=(0.0, 0.0),
        tile_name="t", base_features={},
        compiler=types.SimpleNamespace(vllm_url="", api_key="", model="m"),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [types.SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="", question_verdicts=[],
    )]}
    return loop


def _answers(monkeypatch, viewpoints: list[dict]) -> list[str]:
    seen: list[str] = []

    def _answer(*, schema, **_kw):
        if "request_second_pass" in schema["properties"]["terminal"]["enum"]:
            seen.append("extension_allowed")
            return {"terminal": "request_second_pass", "target_fid": "buildings_1",
                    "rationale": "the roof colour is unresolved", "reason": "look again",
                    "viewpoints_to_revisit": viewpoints}
        seen.append("forced")
        return {"terminal": "submit_final_target", "target_fid": "buildings_1",
                "rationale": "the only candidate"}

    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.setattr(reasoner_agent, "format_to_schema_with_repair", _answer)
    return seen


@pytest.mark.parametrize("viewpoints", [[], [{"target_fid": "gone_9"}]])
def test_a_request_that_adds_no_stop_is_answered_by_the_forced_judge(tmp_path, monkeypatch, viewpoints):
    seen = _answers(monkeypatch, viewpoints)
    loop = _loop()

    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)

    assert seen == ["extension_allowed", "forced"]
    assert decision["terminal"] == "submit_final_target"
    assert (decision["target_fid"], decision["commit_path"]) == ("buildings_1", "judge")
    assert loop.state.judge_extension_count == 2
    asked = json.loads((tmp_path / "flight" / "judge" / "extension_00.json").read_text())
    assert asked["decision"]["terminal"] == "request_second_pass"
    assert asked["decision"]["target_fid"] == "buildings_1"


def test_the_replay_flies_the_commit_leg(tmp_path, monkeypatch):
    _answers(monkeypatch, [{"target_fid": "gone_9"}])
    monkeypatch.setattr(rc, "crop_observation", lambda *_a, **_k: None)
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    loop = _loop()
    cfg = rc.RunConfig(sensor="nadir_1008_90")
    tour = types.SimpleNamespace(viewpoints=[
        TourViewpoint(fid="stop_000", xy=(100.0, 100.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
    ], cursor=0)
    state = types.SimpleNamespace(pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0,
                                  step_idx=0, belief_snapshot=None, visited_xy=[])
    state.record_visit = lambda: state.visited_xy.append(tuple(state.pose_xy))
    assets = types.SimpleNamespace(
        bounds=types.SimpleNamespace(x_min=0.0, y_min=0.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, grid_shape=(50, 50),
    )
    episode = types.SimpleNamespace(map_name="birmingham_block_1", description="the red roof",
                                    episode_id="ep")
    sensor = types.SimpleNamespace(detect=lambda *_a, **_k: [])
    rc._compliant_parallel_sweep(
        cfg=cfg, state=state, assets=assets, episode=episode, tile_frame=None,
        perception=sensor, search_loop=loop, feature_tour=tour,
    )
    assert state.belief_snapshot.confirmed_target_xy == (41.0, 21.0)

    rc._synthesize_compliant_trajectory(
        cfg=cfg, state=state, episode=episode, feature_tour=tour,
        start_pose_xyh=(0.0, 0.0, 0.0), start_alt=120.0,
    )
    flown = json.loads((tmp_path / "run" / "compliant_trajectory.json").read_text())
    assert flown["descent_xy"] == [41.0, 21.0] and flown["commit_reached"]


def test_an_object_only_the_prior_graph_holds_adds_no_stop(tmp_path, monkeypatch):
    """A stop is appended over a node of the runtime graph the tour flies
    over; an object only the frozen prior graph holds places no stop, so the
    request is answered by the forced pass."""
    seen = _answers(monkeypatch, [{"target_fid": "buildings_9"}])
    loop = _loop()
    prior = MapObject(id="buildings_9", class_name="buildings", name=None, tags={},
                      centroid=(30, 30), bbox=(29, 29, 31, 31), cell_count=9, orientation=None)
    loop._graph = ObjectGraph(nodes={"buildings_9": prior}, edges={}, cell_size_m=2.0)
    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)
    assert seen == ["extension_allowed", "forced"] and decision["terminal"] == "submit_final_target"
