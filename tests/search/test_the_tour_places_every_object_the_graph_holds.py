"""The tour places every object the graph holds, a prior or a detection.

A leaf's object is the observation's ``target_fid`` (else the leaf's
referent): a prior by its OSM fid (``<category>_<i>``) or a runtime
detection (``detected_<N>``), which a recompile mid-flight aims at. The
tour resolves either through the graph node's centroid cell, the way every
other reader places a node, so a stop sits over each; an id the graph does
not hold places no stop.
"""

from __future__ import annotations

import numpy as np

from worlds.search.reasoning.tour_synth import (
    Observation,
    ReasonerPlan,
    TourSynthesizerConfig,
    synthesize_tour,
)
from worlds.sws.graph.model import MapObject, ObjectGraph

_BOUNDS = (100.0, 200.0, 500.0, 600.0)
_CELL_M = 2.0


def _node(fid: str, cls: str, cells: list[list[int]], provenance: str = "prebaked") -> MapObject:
    arr = np.asarray(cells, dtype=np.int32)
    return MapObject(
        id=fid, class_name=cls, name=None, tags={"source": "osm"},
        centroid=(int(arr[:, 0].mean()), int(arr[:, 1].mean())),
        bbox=(int(arr[:, 0].min()), int(arr[:, 1].min()), int(arr[:, 0].max()), int(arr[:, 1].max())),
        cell_count=len(cells), orientation=None, orientation_confidence=0.0, provenance=provenance, cells=arr,
    )


def _graph() -> ObjectGraph:
    nodes = {
        "buildings_0": _node("buildings_0", "buildings", [[10, 10], [10, 11], [11, 10], [11, 11]]),
        "roads_1": _node("roads_1", "roads", [[20, 5], [20, 6], [20, 7]]),
        "detected_0": _node("detected_0", "car", [[150, 150]], provenance="detected"),
    }
    return ObjectGraph(nodes=nodes, edges={fid: [] for fid in nodes}, cell_size_m=_CELL_M)


def _tour(targets: list[str]):
    plan = ReasonerPlan(
        h_index=0,
        observations=[Observation(target_fid=fid, question_ids=[f"r0::q{i}"]) for i, fid in enumerate(targets)],
        questions=[{"id": f"r0::q{i}", "kind": "leaf", "text": "is it red?", "referent_fid": fid}
                   for i, fid in enumerate(targets)],
    )
    return synthesize_tour(plans=[plan], runtime_graph=_graph(), start_xy=(100.0, 200.0), bounds=_BOUNDS,
                           cell_size_m=_CELL_M, cfg=TourSynthesizerConfig(altitude_m=60.0))


def test_a_prior_and_a_detection_each_get_a_stop_over_their_centroid():
    stops = _tour(["roads_1", "detected_0"])
    over = {o.target_fid: s.pose[:2] for s in stops for o in s.observations}
    assert set(over) == {"roads_1", "detected_0"}
    # The detection's centroid cell (150, 150): the stop's pose snaps to the 5 m lattice above it.
    x, y = 100.0 + 150.5 * _CELL_M, 200.0 + 150.5 * _CELL_M
    assert abs(over["detected_0"][0] - x) <= 2.5 and abs(over["detected_0"][1] - y) <= 2.5


def test_an_id_the_graph_does_not_hold_places_no_stop():
    stops = _tour(["buildings_0", "cityref_7"])
    assert [o.target_fid for s in stops for o in s.observations] == ["buildings_0"]
