"""A Reasoner is told one story of its stages, in the paper's terms.

The paper's Reasoner runs Interpret, Ground and Ask, then answers a packet
at every stop. Every served text numbers the same three stages and names
them as the paper does (Ask's reply is a response-format JSON object, not a
tool call), and the system prompt names the stop round's two answers.
"""

from __future__ import annotations

import json

from worlds.search.reasoning import packets
from worlds.search.reasoning.reasoner_agent import _REASONER_SYSTEM_PROMPT


def _served() -> dict[str, str]:
    return {
        "system": _REASONER_SYSTEM_PROMPT,
        "interpret": packets.build_intel_packet("find the red car", "grid 10x10", examiner_enabled=True),
        "ground": packets.build_tools_packet(examiner_enabled=True),
        "ask": packets.build_tour_plan_packet(
            expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"],
            sam_concept_union=["car"], examiner_enabled=True),
        "stop": packets.build_stop_decision_packet(
            stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=90.0,
            step_idx=0, observations_with_verdicts=[], examiner_enabled=True, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[]),
        "schemas": json.dumps([packets.INTERPRET_PLAN_SCHEMA, packets.SUBMIT_TOUR_PLAN_SCHEMA,
                               packets.RECORD_EVIDENCE_TOOL, packets.DONE_QUERYING_TOOL]),
    }


def test_each_packet_opens_on_its_stage():
    served = _served()
    assert served["interpret"].startswith("Stage 1 of 3: INTERPRET.")
    assert served["ground"].startswith("Stage 2 of 3: GROUND.")
    assert served["ask"].startswith(
        "Stage 3 of 3: ASK — commit one JSON object matching the requested schema.")


def test_the_system_prompt_tells_the_same_stages_and_the_stops():
    system = _REASONER_SYSTEM_PROMPT
    for stage in ("Stage 1 (INTERPRET)", "Stage 2 (GROUND)", "Stage 3 (ASK)"):
        assert stage in system, stage
    assert "STOP DECISION" in system and "record_evidence" in system


def test_no_served_text_names_a_stage_or_tool_that_is_not_there():
    for name, text in _served().items():
        for stale in ("TOUR PLAN", "TOOLS)"):
            assert stale not in text, (name, stale)
