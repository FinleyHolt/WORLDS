"""Every fid the runtime graph grounds is a legal target.

Pins the seam that decides which fids a reasoner may rank and the Judge
may commit: the runtime graph, detections included. The release closed
that universe to the receipt's binding candidates, and under an OSM-only
prior no car was ever in it (0 detected commits in 634 episodes).
"""
from __future__ import annotations

from types import SimpleNamespace

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning import judge
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def test_detected_nodes_are_legal_targets(bare_search_loop):
    nodes = {
        "roads_1": SimpleNamespace(centroid=(0, 0)),
        "detected_7": SimpleNamespace(centroid=(4, 9)),
        "ghost": SimpleNamespace(centroid=None),
    }
    loop = bare_search_loop(state=SimpleNamespace(runtime_graph=SimpleNamespace(nodes=nodes)),
                            origin=(100.0, 200.0))
    with loop._lock:
        legal = loop._legal_target_fids_locked()
    assert legal == {"roads_1", "detected_7"}
    assert loop.world_xy_for_node("detected_7") == (100.0 + 9.5 * 2.0, 200.0 + 4.5 * 2.0)
    assert loop.world_xy_for_node("ghost") is None


def test_no_runtime_graph_grounds_nothing(bare_search_loop):
    loop = bare_search_loop(state=SimpleNamespace())
    with loop._lock:
        assert loop._legal_target_fids_locked() == set()


def test_the_judge_may_commit_a_detection_no_reasoner_ranked(tmp_path, monkeypatch):
    """No membership gate stands between the Judge and the graph: a runtime
    detection that grounds is committed as the Judge's own answer even when
    every Reasoner ranked a map feature and no receipt bound it."""
    lot = MapObject(id="parking_0", class_name="parking", name=None, tags={}, centroid=(10, 10),
                    bbox=(8, 8, 12, 12), cell_count=25, orientation=None)
    car = MapObject(id="detected_7", class_name="pois", name="red car", tags={}, centroid=(4, 9),
                    bbox=(4, 9, 4, 9), cell_count=1, orientation=None, provenance="detected")
    graph = ObjectGraph(nodes={"parking_0": lot, "detected_7": car}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=20, width=20, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(SearchLoopConfig(), world, tile_origin_xy=(100.0, 200.0), tile_name="t",
                      base_features={}, compiler=SimpleNamespace(vllm_url="u", api_key="", model="m"))
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_candidates = {0: [SimpleNamespace(
        target_fid="parking_0", rank=0, prose_belief="the lot", question_verdicts=[])]}
    monkeypatch.setattr(judge, "_bound_blocks_for_budget", lambda blocks, **_kw: blocks)
    monkeypatch.setattr(reasoner_agent, "format_to_schema_with_repair", lambda **_kw: {
        "terminal": "submit_final_target", "target_fid": "detected_7", "rationale": "the red car itself"})

    decision = loop.judge_tour_end(operator_intel="the red car in the lot", workdir=tmp_path)

    assert (decision["target_fid"], decision["commit_path"]) == ("detected_7", "judge")
    assert loop.snapshot().confirmed_target_xy == (100.0 + 9.5 * 2.0, 200.0 + 4.5 * 2.0)
