"""A failure while the Judge's prompt is bounded takes the fallback ladder.

Bounding reads the served window and a tokenizer, and either can fail; the
call then has no answer, like a call that raised, and the ladder commits
(here the rank-0 consensus, since the constrained re-judge is bounded the
same way). Nothing escapes ``judge_tour_end``. Vacuity floor: the bounding
step really ran and raised on both passes.
"""

from __future__ import annotations

from types import SimpleNamespace

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def test_a_bounding_failure_is_a_judge_with_no_answer(tmp_path, monkeypatch):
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
    raised: list[str] = []

    def _bound(blocks, **_kw):
        raised.append("bound")
        raise RuntimeError("no endpoint spec installed")

    monkeypatch.setattr(judge, "_bound_blocks_for_budget", _bound)

    decision = loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)

    assert raised == ["bound", "bound"]
    assert decision["commit_path"] == "judge_unanswered:rank0_consensus"
    assert decision["target_fid"] == "buildings_1"
