"""The Judge reads the graph around the candidates in both arms.

The paper's No-Examiner arm removes the Examiner and nothing else, so the
Judge's RUNTIME NEIGHBOURS block is built the same way in both: around every
candidate a Reasoner ranks (rank 0 and the alternatives), plus, when the
Examiner ran, every object it named. Vacuity floor: without the Examiner
the block still lists the detection beside the Reasoners' rank-1 candidate,
and with it the block also covers the object the Examiner named.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _node(fid: str, centroid: tuple[int, int], provenance: str = "prebaked") -> MapObject:
    r, c = centroid
    return MapObject(id=fid, class_name="buildings" if provenance == "prebaked" else "car",
                     name=None, tags={}, centroid=centroid, bbox=(r - 1, c - 1, r + 1, c + 1),
                     cell_count=9, orientation=None, provenance=provenance)


@pytest.mark.parametrize("examiner_enabled", [False, True])
def test_the_neighbours_block_covers_every_ranked_candidate(tmp_path, monkeypatch, examiner_enabled):
    graph = ObjectGraph(nodes={
        "buildings_1": _node("buildings_1", (10, 10)),
        "buildings_2": _node("buildings_2", (200, 200)),
        "detected_3": _node("detected_3", (205, 205), "detected"),
        "buildings_4": _node("buildings_4", (400, 400)),
        "detected_5": _node("detected_5", (402, 402), "detected"),
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=500, width=500, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(examiner_enabled=examiner_enabled), world, tile_origin_xy=(0.0, 0.0),
        tile_name="t", base_features={},
        compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [
        SimpleNamespace(target_fid=fid, rank=rank, prose_belief="", question_verdicts=[])
        for rank, fid in enumerate(("buildings_1", "buildings_2"))
    ]}
    if examiner_enabled:
        loop.state._examiner_verdict_archive = [
            {"candidate_fid": "buildings_1", "satisfying_fid": "buildings_4"},
        ]
    seen: dict = {}

    def _judge(*, blocks, **_kw):
        seen["neighbours"] = blocks.neighbours_block
        return {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"}

    monkeypatch.setattr(judge, "run_judge", _judge)
    loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)

    block = seen["neighbours"]
    assert "Neighbours of buildings_1" in block and "Neighbours of buildings_2" in block
    assert "detected_3" in block
    assert ("Neighbours of buildings_4" in block) is examiner_enabled
    assert ("detected_5" in block) is examiner_enabled


def test_the_neighbours_block_leads_with_every_reasoners_rank_zero(tmp_path, monkeypatch):
    """The prompt bound trims the block from its end, so it is ordered by
    rank across the Reasoners: every rank 0 before any alternative."""
    graph = ObjectGraph(nodes={
        fid: _node(fid, (10 + 20 * i, 10)) for i, fid in enumerate(("buildings_1", "buildings_2", "buildings_3"))
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=100, width=100, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(SearchLoopConfig(examiner_enabled=False), world, tile_origin_xy=(0.0, 0.0),
                      tile_name="t", base_features={},
                      compiler=SimpleNamespace(vllm_url="", api_key="", model=""))
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0, 1}
    belief = lambda fid, rank: SimpleNamespace(target_fid=fid, rank=rank, prose_belief="",  # noqa: E731
                                               question_verdicts=[])
    loop.state.reasoner_candidates = {0: [belief("buildings_1", 0), belief("buildings_2", 1)],
                                      1: [belief("buildings_3", 0)]}
    seen: dict = {}
    monkeypatch.setattr(judge, "run_judge", lambda *, blocks, **_kw: seen.update(n=blocks.neighbours_block) or {
        "terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"})
    loop.judge_tour_end(operator_intel="the building", workdir=tmp_path)
    heads = [line.split(" within")[0].split()[-1] for line in seen["n"].splitlines()
             if line.startswith("  Neighbours of")]
    assert heads == ["buildings_1", "buildings_3", "buildings_2"]
