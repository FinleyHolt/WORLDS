"""The Judge's commit stands while extensions remain.

A commit the Judge makes with a terse rationale, beside a same-class
neighbour, under an instruction that names a colour, is the Judge's answer:
it lands as ``commit_path: judge`` and no second pass is requested on its
behalf. Vacuity floor: every condition a second-pass guard could key on
holds here (extensions left, a vacuous rationale, a discriminating word in
the instruction, a same-class neighbour within 80 m).
"""

from __future__ import annotations

from types import SimpleNamespace

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _building(fid: str, centroid: tuple[int, int]) -> MapObject:
    r, c = centroid
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=centroid,
                     bbox=(r - 1, c - 1, r + 1, c + 1), cell_count=9, orientation=None)


def test_a_terse_commit_beside_a_same_class_neighbour_is_the_judges(tmp_path, monkeypatch):
    graph = ObjectGraph(nodes={
        "buildings_1": _building("buildings_1", (10, 20)),
        "buildings_2": _building("buildings_2", (10, 30)),
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(judge_max_extensions=2), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="a building",
        question_verdicts=[SimpleNamespace(
            question_id="r0::q1", verdict="unknown", evidence="red roof not seen",
            contributing_atomic_ids=(), contributing_sweep_ids=(),
        )],
    )]}
    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.setattr(reasoner_agent, "format_to_schema_with_repair", lambda **_kw: {
        "terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "n/a",
    })

    decision = loop.judge_tour_end(operator_intel="the red building", workdir=tmp_path)

    assert decision["terminal"] == "submit_final_target"
    assert decision["target_fid"] == "buildings_1" and decision["commit_path"] == "judge"
    assert loop.state.judge_extension_count == 0
    assert loop.snapshot().confirmed_target_xy == (41.0, 21.0)


def test_the_judges_own_commit_names_its_tier_with_no_workdir(monkeypatch):
    graph = ObjectGraph(nodes={"buildings_1": _building("buildings_1", (10, 20))},
                        edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="buildings_1", rank=0, prose_belief="a building", question_verdicts=[],
    )]}
    monkeypatch.setattr(judge, "run_judge", lambda **_kw: {
        "terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "the roof",
    })
    decision = loop.judge_tour_end(operator_intel="the building", workdir=None)
    assert decision["commit_path"] == "judge"
