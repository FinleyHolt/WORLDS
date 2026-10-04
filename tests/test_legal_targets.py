"""Every fid the runtime graph grounds is a legal target.

Pins the seam that decides which fids a reasoner may rank and the Judge
may commit: the runtime graph, detections included. The release closed
that universe to the receipt's binding candidates, and under an OSM-only
prior no car was ever in it (0 detected commits in 634 episodes).
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

from worlds.search.search_loop import SearchLoop


def _loop(nodes: dict, prebake_nodes: dict | None = None) -> SearchLoop:
    loop = SearchLoop.__new__(SearchLoop)
    loop._state = SimpleNamespace(runtime_graph=SimpleNamespace(nodes=nodes))
    loop._graph = SimpleNamespace(nodes=prebake_nodes) if prebake_nodes else None
    loop._lock = threading.RLock()
    loop._world_state = SimpleNamespace(grid_domain=SimpleNamespace(cell_size_m=2.0))
    loop._tile_origin_xy = (100.0, 200.0)
    return loop


def test_detected_nodes_are_legal_targets():
    nodes = {
        "roads_1": SimpleNamespace(centroid=(0, 0)),
        "detected_7": SimpleNamespace(centroid=(4, 9)),
        "ghost": SimpleNamespace(centroid=None),
    }
    loop = _loop(nodes)
    with loop._lock:
        legal = loop._legal_target_fids_locked()
    assert legal == {"roads_1", "detected_7"}
    assert loop.world_xy_for_node("detected_7") == (100.0 + 9.5 * 2.0, 200.0 + 4.5 * 2.0)
    assert loop.world_xy_for_node("ghost") is None


def test_no_runtime_graph_grounds_nothing():
    loop = _loop({})
    loop._state = SimpleNamespace()
    with loop._lock:
        assert loop._legal_target_fids_locked() == set()


def test_judge_path_has_no_membership_refusal():
    import inspect

    src = inspect.getsource(SearchLoop)
    assert "_legal_target_fids_locked()" in src
    assert "not in VALID" not in src
