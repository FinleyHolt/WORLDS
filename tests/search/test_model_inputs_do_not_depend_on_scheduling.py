"""What a model reads does not depend on hash seeds or thread timing.

A multi-anchor Find answer lists equidistant candidates by fid, not in the
order a set of fid strings iterates under the interpreter's hash seed. A
Reasoner's round on a stop reads the cross-pollination archive as it stood
when its own stop's prep finished, not as many later stops' rows as the
scheduler let the producer append. A tool turn's calls run together, but
each answer is tagged in the order the model made the calls, so which call
finished first changes no byte; and each Reasoner's round at a stop has a
tool context of its own, so no Reasoner is told it already saw an object
another Reasoner looked at. Vacuity floor: thirty tied candidates, a later
stop's row really is on the archive (the next stop's packet carries it), and
a repeat inside one Reasoner's own turn really is tagged.
"""

from __future__ import annotations

import json

import numpy as np

from tests.wire import map_object, perceive_stop, reasoner_record
from worlds.search import SearchLoopConfig
from worlds.search.llm.tools import ToolContext, search_features
from worlds.sws.graph import attach_mask_cache
from worlds.sws.graph.model import ObjectGraph

TIED = [f"buildings_{i}" for i in range(30)]


def test_equidistant_candidates_list_in_fid_order():
    """Thirty buildings on one spot, between two anchors: every one is as
    far from them as every other, so their order is their ids', and Find's
    first twenty rows are the twenty first ids."""
    nodes = [map_object(fid, (50, 50), half=1) for fid in reversed(TIED)]
    nodes += [map_object("roads_1", (50, 40), cls="roads"), map_object("parking_22", (50, 60), cls="parking")]
    graph = ObjectGraph(nodes={n.id: n for n in nodes}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (100, 100))
    ctx = ToolContext(grid_shape=(100, 100), features={}, graph=graph, cell_size_m=2.0, tile_name="t::equidistant")
    rows = search_features(ctx, anchor_feature_id=["roads_1", "parking_22"], radius_m=50.0)
    assert [r["id"] for r in rows] == sorted(TIED)[:20]


def _box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


def test_a_stop_round_reads_the_sweep_as_its_prep_left_it(engine):
    """The Reasoner asks whether the building is north of a lot with a car
    in it. At stop 0 no car is segmented on the lot, at stop 1 one is: the
    graph's check at stop 1 says so. The producer preps stop 1 before the
    round on stop 0 runs, and that round reads stop 0's check alone."""
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "Is it north of the lot with the car?",
            "referent_fid": "parking_0", "attribute_axis": "spatial_relation",
            "expected_sam_classes": ["car"]}
    asked = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}
    loop = engine([map_object("buildings_1", (66, 50)), map_object("parking_0", (50, 50), cls="parking", half=8)],
                  reasoners=[reasoner_record(0, target_noun="building", observations=[asked], questions=[leaf])],
                  cfg=SearchLoopConfig(examiner_enabled=False))
    engine.serve.commit_fid = "buildings_1"
    kw = dict(center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile)
    perceive_stop(loop, 0, [], **kw)
    perceive_stop(loop, 1, [("car", _box(46, 51, 48, 53), 0.9)], **kw)

    first = loop.advance_at_stop_prep(stop_id="stop_000", pose_xy=(101.0, 101.0), alt_m=90.0,
                                      heading_deg=0.0, observations=[], step_idx=0, frame_idx=0)
    second = loop.advance_at_stop_prep(stop_id="stop_001", pose_xy=(101.0, 101.0), alt_m=90.0,
                                       heading_deg=0.0, observations=[], step_idx=1, frame_idx=1)
    loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=first)
    loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=second)

    at_first, at_second = engine.serve.user_texts("stop_round")
    assert "not present near referent" in at_first and "expected_classes hit" not in at_first
    assert "expected_classes hit: ['car']" in at_second


FEATURES = {"buildings": [{"cells": [[r, c] for r in range(r0, r0 + 4) for c in range(10, 14)],
                           "building": "yes", "name": f"Hall {k}"} for k, r0 in enumerate((10, 30, 50))]}
LOOK = [("search_features", {"query": "hall"}), ("get_feature_context", {"feature_id": "buildings_0"})]


def _tool_turns(engine) -> None:
    """Each Reasoner's round: one turn of LOOK's calls at once, then its ranking."""
    from tests.wire import _since_last_user, _tool_call

    def stop_round(body):
        if any(m.get("role") == "tool" for m in _since_last_user(body.get("messages") or [])):
            return engine.serve.stop_round(body)
        return {"role": "assistant", "content": "", "reasoning_content": "look",
                "tool_calls": [_tool_call(name, args) for name, args in LOOK]}

    engine.serve.script["stop_round"] = stop_round


def _slowed(monkeypatch, slow: str) -> None:
    """The ``slow`` tool answers last, whatever order the model called it in."""
    import time

    from worlds.search.llm.tools import dispatch

    inner = dispatch._dispatch_tool_inner

    def late(ctx, name, args):
        if name == slow:
            time.sleep(0.3)
        return inner(ctx, name, args)

    monkeypatch.setattr(dispatch, "_dispatch_tool_inner", late)


def _round_reads(engine, loop, order: list[int]) -> dict[int, list[str]]:
    """Run each Reasoner's round at one stop in ``order``; each one's tool
    answers, as its next request carried them."""
    prep = loop.advance_at_stop_prep(stop_id="stop_000", pose_xy=(24.0, 60.0), alt_m=90.0,
                                     heading_deg=0.0, observations=[], step_idx=0, frame_idx=0)
    reads: dict[int, list[str]] = {}
    for rid in order:
        before = len(engine.serve.bodies("stop_round"))
        loop.advance_at_stop_reasoner_for_rid(rid=rid, prep_record=prep)
        (_, ranked) = engine.serve.bodies("stop_round")[before:]
        reads[rid] = [m["content"] for m in ranked["messages"] if m.get("role") == "tool"]
    return reads


def _loop(engine, rids):
    def leaf(rid: int) -> dict:
        return {"id": f"r{rid}::q1", "kind": "leaf", "text": "is it a hall?", "referent_fid": "buildings_0"}

    return engine(features=FEATURES, grid_shape=(64, 64), cfg=SearchLoopConfig(examiner_enabled=False),
                  reasoners=[reasoner_record(rid, target_noun="hall", questions=[leaf(rid)], observations=[
                      {"target_fid": "buildings_0", "question_ids": [f"r{rid}::q1"]}]) for rid in rids])


def test_a_tool_turns_answers_read_alike_whichever_call_finishes_first(engine, monkeypatch):
    _tool_turns(engine)
    reads = []
    for slow in ("search_features", "get_feature_context"):
        with monkeypatch.context() as m:
            _slowed(m, slow)
            reads.append(_round_reads(engine, _loop(engine, [0]), [0])[0])
    assert reads[0] == reads[1]
    # In the model's order: Find returned the hall the Inspect then read.
    found, inspected = (json.loads(r) for r in reads[0])
    assert "_seen_in_call" not in found[0] and inspected["_seen_in_call"] == 1


def test_each_reasoners_round_at_a_stop_reads_alike_whichever_runs_first(engine):
    _tool_turns(engine)
    first = _round_reads(engine, _loop(engine, [0, 1]), [0, 1])
    second = _round_reads(engine, _loop(engine, [0, 1]), [1, 0])
    assert first == second and first[0] == first[1]
