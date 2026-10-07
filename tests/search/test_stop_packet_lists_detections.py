"""The stop packet lists the objects segmented at this stop.

A reasoner can only rank a detection it has seen; the packet lists every
runtime row perceived at the stop it serves, surest first, with label,
colour votes, position, range and bearing from the stop and the ground it
sits on. The rows are read off the Reasoner's request to the loopback
serve, the stops' frames folded through the loop's own perception step.
"""
from __future__ import annotations

import re

import numpy as np

from tests.wire import grade_stop, map_object, perceive_stop, reasoner_record
from worlds.search.feature_tour import TourViewpoint
from worlds.search.reasoning.packets import build_stop_decision_packet


def test_packet_renders_the_rows():
    packet = build_stop_decision_packet(
        stop_id="stop_000",
        pose_xy=(10.0, 20.0),
        alt_m=120.0,
        step_idx=3,
        observations_with_verdicts=[],
        detections_in_view=[
            {"fid": "detected_3", "label": "white car", "colour": "white x4", "confidence": 0.91,
             "world_xy": (30.0, 40.0), "distance_m": 28.3, "bearing_deg": 45, "ground": "6 m north of parking_0"},
        ], examiner_enabled=True, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None,
    )
    assert "Objects segmented at this stop" in packet
    assert "detected_3 label='white car' colour=white x4 conf=0.91" in packet
    assert "ground: 6 m north of parking_0" in packet
    assert "runtime row is a candidate like any map feature" in packet
    empty = build_stop_decision_packet(
        stop_id="s", pose_xy=(0.0, 0.0), alt_m=1.0, step_idx=0, observations_with_verdicts=[], examiner_enabled=True, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[],
    )
    assert "(none)" in empty


def _box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def _rows(packet: str) -> list[str]:
    block = packet.split("Objects segmented at this stop", 1)[1].split("\n---", 1)[0]
    return [line.strip() for line in block.splitlines()[1:] if line.strip()]


def test_rows_come_from_this_stops_frame_surest_first_with_their_ground(engine):
    """Two stops are perceived before either is graded: each stop's packet
    lists the rows its own frame segmented, surest first, each placed from
    that stop and from the lot it sits on (the car stands 8 m north of the
    lot's centre); a stop no frame was kept for lists none."""
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "is a white car in the lot?",
            "referent_fid": "parking_0", "attribute_axis": "other"}
    asked = {"target_fid": "parking_0", "question_ids": ["r0::q1"]}
    loop = engine([map_object("parking_0", (40, 40), cls="parking", half=8)],
                  reasoners=[reasoner_record(0, target_noun="car", observations=[asked],
                                             questions=[leaf], concepts=["car"])],
                  instruction="the white car in the lot")
    engine.serve.commit_fid = "parking_0"
    first = [("roof", _box(37, 41, 28, 34), 0.5), ("car", _box(58, 63, 28, 34), 0.91)]
    perceive_stop(loop, 0, first, center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile)
    perceive_stop(loop, 1, [("van", _box(40, 45, 40, 45), 0.8)], center_xy=(140.0, 100.0),
                  half_m=50.0, tile=engine.tile)
    fid = {node.name: f for f, node in loop.runtime_graph.nodes.items() if node.name}
    for step, xy in ((0, (100.0, 100.0)), (1, (140.0, 100.0)), (7, (60.0, 60.0))):
        grade_stop(loop, TourViewpoint(fid=f"stop_{step:03d}", xy=xy, observations=(asked,)), workdir=engine.workdir, step_idx=step)

    stop0, stop1, unseen = (_rows(p) for p in engine.serve.user_texts("stop_round"))
    assert [row.split(" ", 1)[0] for row in stop0] == [fid["car"], fid["roof"]]
    assert re.match(rf"{fid['car']} label='car' colour=[a-z]+ \d+%(, [a-z]+ \d+%)? conf=0\.91 ", stop0[0]), stop0[0]
    assert stop0[0].endswith("conf=0.91 world_xy=(81.0, 89.0) 22 m at 240 deg from the stop; "
                             "ground: 8 m north of parking_0")
    assert stop0[1].endswith("conf=0.50 world_xy=(81.0, 111.0) 22 m at 300 deg from the stop")
    assert [row.split(" ", 1)[0] for row in stop1] == [fid["van"]]
    assert unseen == ["(none)"]
