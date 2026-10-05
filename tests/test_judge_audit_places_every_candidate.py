"""Each pass through the Judge leaves where every ranked candidate stands.

Candidate coverage asks whether a Reasoner ranked something inside the
target's ring at adjudication. A prior object can be placed from the bake
later, a detection cannot: it exists only in that episode's runtime graph.
So the audit copy of each pass, ``flight/judge/extension_<n>.json``, carries
``candidate_world_xy`` for every candidate any Reasoner ranked, ``None`` for
one that does not ground. Vacuity floor: a prior node, a detection and an
unknown fid are all ranked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import worlds.search.reasoning.judge as judge_mod
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _node(fid: str, centroid: tuple[int, int], provenance: str) -> MapObject:
    return MapObject(id=fid, class_name="buildings", name=None, tags={}, centroid=centroid,
                     bbox=(0, 0, 1, 1), cell_count=1, orientation=None, provenance=provenance)


def test_the_judge_audit_places_every_ranked_candidate(tmp_path, monkeypatch):
    graph = ObjectGraph(nodes={
        "buildings_1": _node("buildings_1", (10, 20), "prebaked"),
        "detected_3": _node("detected_3", (30, 40), "detected"),
    }, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(100.0, 200.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
        observation_backend="ortho",
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    belief = lambda fid, rank: SimpleNamespace(target_fid=fid, rank=rank, prose_belief="", question_verdicts=[])  # noqa: E731
    loop.state.reasoner_alive_rids = {0, 1}
    loop.state.reasoner_candidates = {
        0: [belief("buildings_1", 0), belief("detected_3", 1)],
        1: [belief("gone_9", 0)],
    }
    monkeypatch.setattr(judge_mod, "run_judge", lambda **kw: {
        "terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "detected_3"}],
    })
    loop.judge_tour_end(operator_intel="the tall house", workdir=tmp_path)
    audit = json.loads((tmp_path / "flight" / "judge" / "extension_00.json").read_text())
    assert audit["candidate_world_xy"] == {
        "buildings_1": [100.0 + 20.5 * 2.0, 200.0 + 10.5 * 2.0],
        "detected_3": [100.0 + 40.5 * 2.0, 200.0 + 30.5 * 2.0],
        "gone_9": None,
    }
