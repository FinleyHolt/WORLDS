"""When the Judge gives no valid answer, the ladder runs in the paper's order.

"If the Judge returns no valid identifier, it is re-run under tighter
constraints, then the candidate the Reasoners agree on most is taken, then
the best-ranked candidate before flight." In code: the Judge, a re-judge
whose ``target_fid`` is restricted to the groundable candidates, the rank-0
consensus, the ground walk, the pre-flight binding, the first grounded
question-tree leaf. Each tier stamps its own ``commit_path``. The re-judge
answers before the consensus does: here it names the Reasoners' rank-1
candidate, which the consensus would never pick. Vacuity floor: every tier
is reached by exactly one case below, and the Judge's own call raised in
each.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _building(fid: str, centroid: tuple[int, int]) -> MapObject:
    r, c = centroid
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=centroid,
                     bbox=(r - 1, c - 1, r + 1, c + 1), cell_count=9, orientation=None)


def _belief(fid: str, rank: int) -> SimpleNamespace:
    return SimpleNamespace(target_fid=fid, rank=rank, prose_belief="", question_verdicts=[])


def _loop(ranked: list[str], binding: list[str], leaf: str) -> SearchLoop:
    graph = ObjectGraph(nodes={
        fid: _building(fid, (10, 10 + 5 * i))
        for i, fid in enumerate(("buildings_1", "buildings_2", "buildings_3", "buildings_4"))
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [_belief(fid, rank) for rank, fid in enumerate(ranked)]}
    loop.state.reasoner_finalized = {0: {"tour_plan_receipt": {"bindings": [
        {"status": "resolved", "candidates": [{"feature_id": fid} for fid in binding]},
    ]}}}
    loop.state.reasoner_questions = {0: [{"id": "r0::q1", "kind": "leaf", "referent_fid": leaf}]}
    return loop


@pytest.mark.parametrize("ranked, binding, leaf, rejudge, fid, path", [
    (["buildings_1", "buildings_2"], [], "", "buildings_2", "buildings_2",
     "judge_unanswered:reasoned_constrained"),
    (["buildings_1", "buildings_2"], [], "", None, "buildings_1",
     "judge_unanswered:rank0_consensus"),
    (["gone_1", "buildings_2"], [], "", None, "buildings_2",
     "judge_unanswered:rank0_then_groundwalk"),
    (["gone_1"], ["gone_2", "buildings_3"], "buildings_4", None, "buildings_3",
     "judge_unanswered:preflight_binding"),
    (["gone_1"], ["gone_2"], "buildings_4", None, "buildings_4",
     "judge_unanswered:preflight_leaf"),
])
def test_a_judge_that_raises_takes_the_ladder_in_order(
    tmp_path, monkeypatch, ranked, binding, leaf, rejudge, fid, path,
):
    loop = _loop(ranked, binding, leaf)
    calls: list[str] = []

    def _answer(*, schema, **_kw):
        constrained = "enum" in schema["properties"]["target_fid"]
        calls.append("constrained" if constrained else "judge")
        if constrained and rejudge is not None:
            return {"terminal": "submit_final_target", "target_fid": rejudge, "rationale": "r"}
        raise ValueError("unparseable after repair")

    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.setattr(reasoner_agent, "format_to_schema_with_repair", _answer)

    decision = loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)

    assert calls[0] == "judge"
    assert (decision["target_fid"], decision["commit_path"]) == (fid, path)
    assert loop.snapshot().confirmed_target_xy is not None
