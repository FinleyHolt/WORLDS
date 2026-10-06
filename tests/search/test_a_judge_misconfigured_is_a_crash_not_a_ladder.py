"""A Judge call that cannot be made is the method's crash, not a Judge with no answer.

The fallback ladder answers only for the model: an answer that stays
unparseable through its repair turns, a 4xx refusal, a terminal the schema
did not offer (``test_the_judge_and_examiner_one_layer_down.py``). A
configuration or programming error is not the model's: no reasoning effort
configured (the sampling helper refuses to ride the serve's default), or no
endpoint spec installed when the prompt is bounded to the served window.
It propagates out of ``judge_tour_end``, so the runner lands the episode
``crashed`` with its traceback instead of a quiet ladder commit. Vacuity
floor: with the effort set, the same pass reaches the transport, so the
raise below was the missing effort's.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _loop(tmp_path) -> SearchLoop:
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9, orientation=None)
    graph = ObjectGraph(nodes={"buildings_1": node}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="", question_verdicts=[],
    )]}
    return loop


def test_a_bounding_failure_propagates_and_no_ladder_commits(tmp_path, monkeypatch):
    raised: list[str] = []

    def _bound(blocks, **_kw):
        raised.append("bound")
        raise RuntimeError("no endpoint spec installed")

    monkeypatch.setattr(judge, "_bound_blocks_for_budget", _bound)
    with pytest.raises(RuntimeError, match="no endpoint spec installed"):
        _loop(tmp_path).judge_tour_end(operator_intel="the building", workdir=tmp_path)
    assert raised == ["bound"]
    assert not (tmp_path / "flight" / "commit_decision.json").exists()


def test_a_missing_reasoning_effort_surfaces(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT", raising=False)
    posted: list[dict] = []

    def _post(_url, _key, **body):
        posted.append(body)
        raise AssertionError("no request is sent without an effort")

    monkeypatch.setattr(reasoner_agent, "chat_completions_raw", _post)
    with pytest.raises(RuntimeError, match="SEARCH_SAMPLING_REASONING_EFFORT is unset"):
        _loop(tmp_path).judge_tour_end(operator_intel="the building", workdir=tmp_path)
    assert posted == []
    assert not (tmp_path / "flight" / "commit_decision.json").exists()


def test_with_the_effort_set_the_same_pass_reaches_the_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    posted: list[dict] = []

    def _refuse(_url, _key, **body):
        posted.append(body)
        raise RuntimeError("the transport was reached")

    monkeypatch.setattr(reasoner_agent, "chat_completions_raw", _refuse)
    with pytest.raises(RuntimeError, match="the transport was reached"):
        _loop(tmp_path).judge_tour_end(operator_intel="the building", workdir=tmp_path)
    assert posted and posted[0]["reasoning_effort"] == "0.99"
