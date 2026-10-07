"""Every field a schema makes the model fill has a reader.

A field the model must write and nothing reads costs tokens and teaches the
model that its words go nowhere. An Interpret anchor carries
``name_or_concept`` alone, the one field Ask reads. Vacuity floor: the
fields that are read are asked for.
"""

from __future__ import annotations

import json

from worlds.search.reasoning import judge, packets


def _keys(schema: object) -> set[str]:
    """Every property name anywhere in ``schema``."""
    out: set[str] = set()
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k == "properties" and isinstance(v, dict):
                out |= set(v)
            out |= _keys(v)
    elif isinstance(schema, list):
        for v in schema:
            out |= _keys(v)
    return out


UNREAD = {"label"}


def test_no_schema_asks_for_a_field_nothing_reads():
    for schema in (packets.SUBMIT_TOUR_PLAN_SCHEMA, packets.RECORD_EVIDENCE_TOOL,
                   judge._DECISION_SCHEMA_BOTH, judge._DECISION_SCHEMA_FORCED,
                   judge.build_forced_commit_schema(["buildings_1"])):
        assert not _keys(schema) & UNREAD
    anchor = packets.INTERPRET_PLAN_SCHEMA["properties"]["anchors"]["items"]
    assert set(anchor["properties"]) == set(anchor["required"]) == {"name_or_concept"}


def test_the_fields_that_are_read_are_still_asked_for():
    keys = _keys(packets.SUBMIT_TOUR_PLAN_SCHEMA)
    assert {"candidates", "feature_id", "co_equal_with_prev", "referent_fid",
            "expected_sam_classes", "question_ids", "target_fid"} <= keys
    assert {"question_id", "verdict", "evidence"} <= _keys(packets.RECORD_EVIDENCE_TOOL)
    assert "viewpoints_to_revisit" in json.dumps(judge._DECISION_SCHEMA_BOTH)
