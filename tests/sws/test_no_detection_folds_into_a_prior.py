"""No detection is folded into a prior.

A detected object is its own row beside the map feature it sits on; the
only dedup is the tracker's, across frames. A car upserted inside a
parking lot's footprint mints a detected node, leaves the lot untouched,
and confirms nothing.
"""
from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_detected
from worlds.sws.graph.provenance import PRIOR, RUNTIME, build_confirmed_set, classify_node, iter_unified_nodes


def _graph():
    lot = MapObject(
        id="parking_0", class_name="parking", name=None, tags={"amenity": "parking"},
        centroid=(25, 25), bbox=(10, 10, 40, 40), cell_count=961, orientation=None,
    )
    graph = ObjectGraph(nodes={"parking_0": lot}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (50, 50))
    return graph


def test_a_car_on_a_lot_is_its_own_row():
    graph = _graph()
    car = MapObject(
        id="sam_pending_1", class_name="pois", name="white car", tags={"label": "white car"},
        centroid=(20, 20), bbox=(19, 19, 21, 22), cell_count=12, orientation=None,
        provenance="detected", confidence=0.9, observation_count=1, semantic_attributes={"sam_label": {"white car": 1}},
        cells=np.asarray([[r, c] for r in range(19, 22) for c in range(19, 23)], dtype=np.int32),
    )
    fid = upsert_detected(graph, car, set())
    assert fid.startswith("detected_")
    node = graph.nodes[fid]
    assert node.provenance == "detected" and not hasattr(node, "matched_prebake_id")
    lot = graph.nodes["parking_0"]
    assert lot.observation_count == 0 and lot.semantic_attributes == {}
    assert build_confirmed_set(graph) == set()
    states = {fid: state for fid, _n, state, _e in iter_unified_nodes(graph)}
    assert states == {"parking_0": PRIOR, fid: RUNTIME}


def test_a_prior_is_confirmed_only_by_a_percept():
    graph = _graph()
    assert classify_node(graph.nodes["parking_0"], build_confirmed_set(graph)) == PRIOR
    graph.nodes["parking_0"].observation_count = 1
    assert build_confirmed_set(graph) == {"parking_0"}
