"""The stop packet lists the objects segmented at this stop.

A reasoner can only rank a detection it has seen; the packet lists every
runtime row perceived at the stop it serves, with label, colour votes,
position and the ground it sits on.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

from worlds.search.reasoning.stage_prompts import build_stop_decision_packet
from worlds.search.search_loop import SearchLoop, StopPerception


def test_packet_renders_the_rows():
    packet = build_stop_decision_packet(
        stop_id="stop_000",
        pose_xy=(10.0, 20.0),
        alt_m=120.0,
        heading_deg=0.0,
        step_idx=3,
        observations_with_verdicts=[],
        detections_in_view=[
            {"fid": "detected_3", "label": "white car", "colour": "white x4", "confidence": 0.91,
             "world_xy": (30.0, 40.0), "distance_m": 28.3, "bearing_deg": 45, "ground": "beside parking_0 6 m N"},
        ],
    )
    assert "Objects segmented at this stop" in packet
    assert "detected_3 label='white car' colour=white x4 conf=0.91" in packet
    assert "ground: beside parking_0 6 m N" in packet
    assert "runtime row is a candidate like any map feature" in packet
    empty = build_stop_decision_packet(
        stop_id="s", pose_xy=(0.0, 0.0), alt_m=1.0, heading_deg=0.0, step_idx=0, observations_with_verdicts=[]
    )
    assert "(none)" in empty


def test_rows_come_from_this_stops_masks_with_their_ground():
    nodes = {
        "detected_3": SimpleNamespace(name="white car", tags={"label": "white car"}, centroid=(10, 15),
                                      semantic_attributes={"color": {"white": 4, "gray": 1}}, confidence=0.91,
                                      provenance="detected"),
        "detected_8": SimpleNamespace(name="gray roof", tags={}, centroid=(2, 2), semantic_attributes={},
                                      confidence=0.5, provenance="detected"),
        "parking_0": SimpleNamespace(name=None, tags={}, centroid=(11, 15), semantic_attributes={},
                                     confidence=1.0, provenance="prebaked"),
    }
    def proximity(fid, max_m, *, top_k=None, categories=None):
        return [{"neighbor_id": "detected_8", "distance_m": 3.0, "direction": "N"},
                {"neighbor_id": "parking_0", "distance_m": 2.0, "direction": "S"}]
    loop = SearchLoop.__new__(SearchLoop)
    loop._state = SimpleNamespace(
        runtime_graph=SimpleNamespace(nodes=nodes, proximity=proximity),
        perception_by_step={
            0: StopPerception(frames=None, corners=None, masks={"detected_3": {}, "detected_8": {}, "ghost": {}}),
            1: StopPerception(frames=None, corners=None, masks={"parking_0": {}}),
        },
    )
    loop._graph = None
    loop._lock = threading.RLock()
    loop._world_state = SimpleNamespace(grid_domain=SimpleNamespace(cell_size_m=2.0))
    loop._tile_origin_xy = (0.0, 0.0)
    with loop._lock:
        rows = loop._detections_in_view_locked((0.0, 0.0), frame_idx=0)
        later = loop._detections_in_view_locked((0.0, 0.0), frame_idx=1)
        unseen = loop._detections_in_view_locked((0.0, 0.0), frame_idx=7)
    # stop 0's packet lists stop 0's detections after stop 1 was perceived
    assert [r["fid"] for r in later] == ["parking_0"] and unseen == []
    assert [r["fid"] for r in rows] == ["detected_3", "detected_8"]
    car = rows[0]
    assert car["label"] == "white car" and car["colour"] == "white x4, gray x1"
    assert car["world_xy"] == (31.0, 21.0) and car["ground"] == "beside parking_0 2 m S"
    assert rows[1]["ground"] == "beside parking_0 2 m S"
