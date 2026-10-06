"""The prompts a Reasoner or the Examiner is served name only what runs.

A served text that promises a reader which does not exist teaches the
model to write for nobody: ``open_questions`` were filed "for the runtime
scout" no code read, the Interpret discriminators fed a "citation gate" that
was collected and dropped, and the summariser was told to keep a critic's
verdicts though no critic runs. Each test pins one such text away.
"""

from __future__ import annotations

import json

from worlds.search.reasoning import stage_prompts


def _tour_plan_served() -> str:
    return json.dumps(stage_prompts.SUBMIT_TOUR_PLAN_SCHEMA) + stage_prompts.build_tour_plan_packet(
        expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"], sam_concept_union=["car"],
    )


def test_the_ask_has_no_open_questions_and_no_scout():
    served = _tour_plan_served() + stage_prompts.build_tools_packet()
    assert "open_questions" not in served
    assert "scout" not in served
    assert "open_questions" not in json.dumps(stage_prompts.DONE_GRADING_TOOL)


def test_the_intel_packet_names_no_citation_gate():
    packet = stage_prompts.build_intel_packet("find the red car", "grid 10x10")
    schema = json.dumps(stage_prompts.INTERPRET_PLAN_SCHEMA)
    for text in (packet, schema):
        assert "citation gate" not in text and "scout" not in text


def test_the_tools_packet_names_no_legacy_field():
    assert "candidate_mask_ids" not in stage_prompts.build_tools_packet()


def test_the_ask_and_the_stop_packet_describe_the_examiner_that_runs():
    stop = stage_prompts.build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=120.0, heading_deg=0.0, step_idx=0,
        observations_with_verdicts=[],
    )
    for text in (_tour_plan_served(), stop):
        for phrase in ("SUBAGENT", "prose answer", "end-of-tour reasoner", "atomic answers"):
            assert phrase not in text, phrase


def test_no_agent_is_told_of_a_critic():
    from worlds.search.llm.compactor import _COMPACT_SYSTEM_PROMPT
    from worlds.search.reasoning.reasoner_agent import _REASONER_SYSTEM_PROMPT

    for text in (_REASONER_SYSTEM_PROMPT, _COMPACT_SYSTEM_PROMPT):
        assert "critic" not in text and "render spec" not in text


def test_expected_sam_classes_is_described_as_the_sweep_checks_it():
    """The sweep intersects a leaf's classes with the classes segmented on its
    referent at the stop (``cross_pollinate``); the guidance says that and no
    more: no "near the referent" radius, no IoU link, no MLLM fallback."""
    served = _tour_plan_served()
    for phrase in ("MLLM", "video adapter", "near the referent", "world-bbox IoU", "question_pair"):
        assert phrase not in served, phrase
    assert "segmented on the referent" in served
