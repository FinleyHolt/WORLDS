"""Ask asks for the JSON object its schema parses, and says what the schema says.

Ask's reply is one strict-schema JSON object, yet its packet asked for "one
bullet per node" with ``label=value`` lines and a ``target_pose=<(x,y)>``,
described a root as ``parent_id=null`` where the schema wants ``""``, called
``co_equal_with_prev`` optional where strict mode requires it, served a
literal ``[{{feature_id, reason}}]``, and placed a grid centroid "in pixel
(row, col) coordinates" beside a ``tile_origin_xy`` no packet serves. Each
of those is pinned away here; the shapes the packet now shows parse as JSON.
"""

from __future__ import annotations

import json
import re

from worlds.search.reasoning import packets


def _ask() -> str:
    """The Ask packet, its line breaks read as spaces."""
    return " ".join(packets.build_tour_plan_packet(
        expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"],
        sam_concept_union=["car"]).split())


def test_the_ask_packet_asks_for_json_not_bullets():
    ask = _ask()
    for stale in ("bullet", "parent_id=<", "target_pose=<", "(x,y)", "kind=leaf",
                  "question <id>:", "observation <i>:", "nine labels"):
        assert stale not in ask, stale
    assert '"parent_id": ""' in ask and '{"target_fid": "<feature_id>", "intel_target"' in ask


def test_every_root_is_an_empty_string_and_every_flag_is_required():
    served = _ask() + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA) + " ".join(
        packets.build_tools_packet().split())
    assert "parent_id=null" not in served
    assert "{{" not in served
    assert not re.search(r"co_equal_with_prev``?\s*\(bool,\s*optional", served)
    assert "optional ``co_equal_with_prev``" not in served
    assert "[{feature_id, reason, co_equal_with_prev}]" in served
    item = packets.SUBMIT_TOUR_PLAN_SCHEMA["properties"]["resolved_bindings"]["items"]
    assert "co_equal_with_prev" in item["properties"]["candidates"]["items"]["required"]


def test_the_coordinate_note_names_only_what_the_tools_return():
    ask = _ask()
    assert "pixel" not in ask and "tile_origin_xy" not in ask


def test_an_observation_names_its_object_by_feature_id_and_no_pose():
    """The planner places each view over the observation's object; a pose
    nothing reads is neither asked for nor offered."""
    observation = packets.SUBMIT_TOUR_PLAN_SCHEMA["properties"]["observations"]["items"]
    assert observation["properties"]["target_fid"] == {
        "type": "string", "minLength": 1,
        "description": observation["properties"]["target_fid"]["description"]}
    served = _ask() + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA)
    assert "target_pose" not in served


def test_the_node_shapes_the_packet_shows_are_the_schemas_fields():
    node_fields = set(packets.SUBMIT_TOUR_PLAN_SCHEMA["properties"]["questions"]["items"]["required"])
    obs_fields = set(packets.SUBMIT_TOUR_PLAN_SCHEMA["properties"]["observations"]["items"]["required"])
    ask = _ask()
    for field in node_fields | obs_fields:
        assert f'"{field}":' in ask, field


def test_an_unresolved_binding_is_named_as_the_schema_names_it():
    """The schema has no ``status`` field: a binding is unresolved by being
    an ``unresolved_bindings`` entry."""
    tools = " ".join(packets.build_tools_packet().split())
    assert "status=unresolved" not in tools
    assert "Declaring an ``unresolved_bindings`` entry is the last resort." in tools
