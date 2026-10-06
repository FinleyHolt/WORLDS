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

from benchmarks.citynav.run.replay import synthesize_compliant_trajectory
from tests.wire import answer, map_object, response_schema
from worlds.search import SearchLoopConfig
from worlds.search.feature_tour import TourViewpoint


@pytest.fixture
def loop(engine):
    """A loop over one building, the Reasoner's ranking on it, against the
    serve."""
    built = engine([map_object("buildings_1", (10, 20), half=1)], cfg=SearchLoopConfig(judge_max_extensions=2),
                   prior=[map_object("buildings_9", (30, 30), half=1)])
    built.state.reasoner_alive_rids = {0}
    built.state.reasoner_candidates = {0: [types.SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="", question_verdicts=[],
    )]}
    return built


def _answers(serve, viewpoints: list[dict]) -> list[str]:
    seen: list[str] = []

    def judge(body: dict) -> dict:
        if "request_second_pass" in response_schema(body)["properties"]["terminal"]["enum"]:
            seen.append("extension_allowed")
            return answer({"terminal": "request_second_pass", "target_fid": "buildings_1",
                           "rationale": "the roof colour is unresolved", "reason": "look again",
                           "viewpoints_to_revisit": viewpoints})
        seen.append("forced")
        return answer({"terminal": "submit_final_target", "target_fid": "buildings_1",
                       "rationale": "the only candidate"})

    serve.script["judge"] = judge
    return seen


@pytest.mark.parametrize("viewpoints", [[], [{"target_fid": "gone_9"}]])
def test_a_request_that_adds_no_stop_is_answered_by_the_forced_judge(tmp_path, engine, loop, viewpoints):
    seen = _answers(engine.serve, viewpoints)

    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)

    assert seen == ["extension_allowed", "forced"]
    assert decision["terminal"] == "submit_final_target"
    assert (decision["target_fid"], decision["commit_path"]) == ("buildings_1", "judge")
    assert "Extension cap reached (2/2)" in engine.serve.user_texts("judge")[1]
    asked = json.loads((tmp_path / "flight" / "judge" / "extension_00.json").read_text())
    assert asked["decision"]["terminal"] == "request_second_pass"
    assert asked["decision"]["target_fid"] == "buildings_1"


def test_the_replay_flies_the_commit_leg(tmp_path, monkeypatch, engine, loop, sweep):
    _answers(engine.serve, [{"target_fid": "gone_9"}])
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    tour = types.SimpleNamespace(viewpoints=[
        TourViewpoint(fid="stop_000", xy=(100.0, 100.0), altitude_m=90.0, heading_deg=0.0),
    ], cursor=0)
    state = types.SimpleNamespace(pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0,
                                  step_idx=0, belief_snapshot=None, visited_xy=[])
    state.record_visit = lambda: state.visited_xy.append(tuple(state.pose_xy))
    episode = types.SimpleNamespace(map_name="birmingham_block_1", description="the red roof",
                                    episode_id="ep")
    sweep(loop, tour, state=state, description=episode.description, grid_shape=(100, 100))
    assert state.belief_snapshot.confirmed_target_xy == (41.0, 21.0)

    synthesize_compliant_trajectory(
        cfg=sweep.cfg, state=state, episode=episode, feature_tour=tour,
        start_pose_xyh=(0.0, 0.0, 0.0), start_alt=120.0,
    )
    flown = json.loads((tmp_path / "run" / "compliant_trajectory.json").read_text())
    assert flown["descent_xy"] == [41.0, 21.0] and flown["commit_reached"]


def test_an_object_only_the_prior_graph_holds_adds_no_stop(tmp_path, engine, loop):
    """A stop is appended over a node of the runtime graph the tour flies
    over; an object only the frozen prior graph holds places no stop, so the
    request is answered by the forced pass."""
    seen = _answers(engine.serve, [{"target_fid": "buildings_9"}])
    assert loop.world_xy_for_node("buildings_9") is not None  # the prior places it
    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)
    assert seen == ["extension_allowed", "forced"] and decision["terminal"] == "submit_final_target"
