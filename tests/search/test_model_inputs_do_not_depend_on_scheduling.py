"""What a model reads does not depend on hash seeds or thread timing.

Two inputs used to: a multi-anchor Find answer listed equidistant candidates
in the order a set of fid strings iterated, which the interpreter's hash seed
decides per process; and a Reasoner's round on a stop read the live
cross-pollination archive, which the producer keeps appending to as it preps
the stops after it, so the packet held as many later stops' rows as the
scheduler had let it reach. Ties now sort by fid, and a round reads the
archive as it stood when its own stop's prep finished. Vacuity floor: thirty
tied candidates, and a later stop's row really is on the archive (the next
stop's packet carries it).
"""

from __future__ import annotations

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
    ctx = ToolContext(grid_shape=(100, 100), features={}, graph=graph, cell_size_m=2.0)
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
