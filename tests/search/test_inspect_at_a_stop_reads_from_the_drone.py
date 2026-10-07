"""Inspect at a stop says where the object stands from the drone hovering there.

Inspect's ``from_drone`` (distance, compass bearing, direction) is measured
from the drone's pose. At a stop the drone hovers over the stop's pose, so a
Reasoner's round and the Examiner's grading both read ``from_drone`` from that
pose. Driven on the wire: the scripted serve calls Inspect, and the tool
result the next request carries is read back.
"""

from __future__ import annotations

import json
import math

from tests.wire import _tool_call, grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint

STOP_XY = (41.0, 21.0)


def _inspections(body: dict) -> list[dict]:
    return [json.loads(m["content"]) for m in body.get("messages") or []
            if m.get("role") == "tool" and m.get("name") == "get_feature_context"]


def _inspect_first(then):
    """A turn that inspects buildings_1 until Inspect has answered, then
    ``then``'s answer."""
    def turn(body: dict) -> dict:
        if not _inspections(body):
            return {"role": "assistant", "content": "", "reasoning_content": "look",
                    "tool_calls": [_tool_call("get_feature_context", {"feature_id": "buildings_1"})]}
        return then(body)
    return turn


def test_inspect_at_a_stop_measures_from_the_stops_pose(engine):
    leaf = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
            "referent_fid": "buildings_1", "attribute_axis": "other"}
    loop = engine([map_object("buildings_1", (10, 20))],
                  reasoners=[reasoner_record(0, target_noun="building", questions=[leaf],
                                             observations=[{"target_fid": "buildings_1",
                                                            "question_ids": ["r0::q1"]}])])
    serve = engine.serve
    serve.question = "is the roof red?"
    serve.script["stop_round"] = _inspect_first(serve.stop_round)
    serve.script["examine"] = _inspect_first(serve.examine)

    grade_stop(loop, TourViewpoint(fid="stop_000", xy=STOP_XY,
                                   observations=({"target_fid": "buildings_1",
                                                  "question_ids": ["r0::q1"]},)), workdir=engine.workdir, step_idx=0)

    for role in ("stop_round", "examine"):
        (result,) = _inspections(serve.bodies(role)[-1])
        x, y = result["world_xy"]
        assert result["from_drone"]["distance_m"] == round(
            math.hypot(x - STOP_XY[0], y - STOP_XY[1]), 1), role
