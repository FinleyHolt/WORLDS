"""The Examiner reads each predicate once, a caption, and the marks it is shown.

Three Reasoners asking the same question put it in REQUIRED PREDICATES
three times (and in the verdict commit, and in the Judge's verdict block).
The crop caption was a debug string (``candidate=… wedge=0 q='…'``). The
text-only call, which has no view, was told of "the marked views" and "a
marked detection's fid from the legend". The verdict commit packet left
``satisfying_fid`` out of the fields it listed and said "finished
querying". The view prompt called mark 1 "the candidate's own mask", while
mark 1 is the candidate's own footprint. And a detection candidate the stop
did not segment again got no mark of its own (its footprint was said to be
"already in the frame"); it now leads its view with its mask footprint from
an earlier stop.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.examination import _examiner_job
from worlds.search.loop_state import StopPerception
from worlds.search.reasoning import examiner_agent as ex
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph import attach_mask_cache, build_object_graph
from worlds.sws.graph.mask_cache import get_mask_cache
from worlds.sws.graph.model import MapObject

GRID = (50, 50)
CORNERS = ((0.0, 100.0), (100.0, 100.0), (100.0, 0.0), (0.0, 0.0))


def test_a_question_three_reasoners_asked_is_one_predicate():
    leaves = {f"r{i}::q1": {"id": f"r{i}::q1", "kind": "leaf", "text": "Is a red car beside it?"}
              for i in range(3)}
    state = SimpleNamespace(runtime_graph=SimpleNamespace(nodes={}))
    job = _examiner_job(
        state, threading.Lock(), obs_idx=0,
        obs={"target_fid": "buildings_1", "question_ids": sorted(leaves)},
        leaf_index=leaves, memory=SimpleNamespace(cache_view=lambda key: ""),
        world_xy=lambda fid: None, marked_views=lambda **kw: [], tool_ctx=lambda: None,
        operator_intel="the red car", stop_id="stop_000", frame_idx=0,
    )
    assert job["bundle"].required_predicates == ["Is a red car beside it?"]
    assert job["questions"] == ["Is a red car beside it?"]
    assert job["question_ids"] == sorted(leaves)


def _loop_with_a_detection() -> SearchLoop:
    """A lot (``parking_0``) and a car detected at an earlier stop
    (``detected_0``), its cells in the graph's mask cache."""
    features = {"parking": [{"cells": [[r, c] for r in range(10, 30) for c in range(10, 30)],
                             "amenity": "parking"}]}
    graph = build_object_graph(features, cell_size_m=2.0, grid_shape=GRID)
    attach_mask_cache(graph, GRID, features=features)
    cells = [(r, c) for r in range(14, 18) for c in range(14, 20)]
    graph.nodes["detected_0"] = MapObject(
        id="detected_0", class_name="pois", name=None, tags={"label": "car"}, centroid=(16, 17),
        bbox=(14, 14, 17, 19), cell_count=len(cells), orientation=None, provenance="detected",
    )
    get_mask_cache(graph).add("detected_0", np.asarray([r * GRID[1] + c for r, c in cells]))
    world = WorldState(grid_domain=GridDomain(height=GRID[0], width=GRID[1], cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features=features, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.perception_by_step = {
        3: StopPerception(frames=[np.full((300, 300, 3), 90, np.uint8)], corners=[CORNERS], masks={}),
    }
    return loop


def test_the_caption_names_the_candidate_and_the_badges():
    loop = _loop_with_a_detection()
    with loop._lock:
        (view,) = loop._build_examiner_crops_locked(
            target_fid="parking_0", questions=["is the lot full?"], frame_idx=3)
    label, _jpeg = view
    assert label.startswith("marked view of candidate parking_0; each numbered badge")
    assert "wedge=" not in label and "q=" not in label


def test_a_detection_the_stop_did_not_segment_leads_with_its_own_footprint():
    loop = _loop_with_a_detection()
    with loop._lock:
        views = loop._build_examiner_crops_locked(
            target_fid="detected_0", questions=["is it red?"], frame_idx=3)
    assert len(views) == 1
    label, jpeg = views[0]
    assert jpeg[:2] == b"\xff\xd8"
    assert "mark 1 = detected_0: the candidate's mask footprint from an earlier stop (car)" in label


def test_the_text_path_is_not_told_of_views_it_does_not_have():
    schema = str(ex._EXAMINER_VERDICT_SCHEMA)
    assert "the marked views when shown" in schema
    assert "a marked detection's fid from the legend" not in schema
    assert "from the legend when shown, or a runtime row from search_features" in schema


def test_the_verdict_commit_lists_every_field_the_schema_requires():
    packet = " ".join(ex._build_verdict_commit_packet(
        candidate_fid="parking_0", required_predicates=["is it red?"]).split())
    assert packet.startswith("You have finished grading.")
    for field in ex._EXAMINER_VERDICT_SCHEMA["required"]:
        assert f"``{field}``" in packet, field
    assert "``satisfying_fid`` (a fid, or null)" in packet


def test_the_view_prompt_names_mark_one_as_the_candidates_footprint():
    prompt = " ".join(ex._VL_EXAMINER_SYSTEM_PROMPT.split())
    assert "own mask when it has one" not in prompt
    assert "mark 1 is the candidate's own footprint" in prompt
