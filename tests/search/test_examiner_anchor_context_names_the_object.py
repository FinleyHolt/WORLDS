"""The Examiner's anchor context names the object's class and world position.

A graph object carries ``class_name``, ``name`` and a grid centroid; the
context line reads the class, the name when there is one, and the centroid
placed in the world frame, the frame every other position the Examiner
reads is in. Vacuity floor: the candidate is a named prior and the line
carries all three.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import worlds.search.reasoning.examiner_agent as examiner_mod
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning.examiner_agent import ExaminerVerdict
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def test_the_anchor_context_reads_class_name_and_world_xy(monkeypatch):
    lot = MapObject(id="parking_3", class_name="parking", name="Roble Lot", tags={},
                    centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9, orientation=None)
    graph = ObjectGraph(nodes={"parking_3": lot}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(100.0, 200.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_questions = {0: [{"id": "r0::q1", "kind": "leaf", "text": "is it full?"}]}
    seen: dict = {}

    def _examine(*, bundle, **_kw):
        seen["context"] = bundle.candidate_anchor_summary
        return ExaminerVerdict(candidate_fid=bundle.candidate_fid)

    monkeypatch.setattr(examiner_mod, "score_one_candidate_vlm", _examine)
    loop.verify_arrival(
        stop_id="stop_000", observations=[{"target_fid": "parking_3", "question_ids": ["r0::q1"]}],
        frame_idx=0, cancel_event=threading.Event(),
    )
    assert seen["context"] == "class=parking, name='Roble Lot', world_xy=(141.0, 221.0)"
