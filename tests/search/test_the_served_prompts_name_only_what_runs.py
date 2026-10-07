"""The prompts a Reasoner or the Examiner is served name only what runs.

A served text that promises a reader which does not exist teaches the
model to write for nobody: ``open_questions`` were filed "for the runtime
scout" no code read, the Interpret discriminators fed a "citation gate" that
was collected and dropped, and the summariser was told to keep a critic's
verdicts though no critic runs. Each test pins one such text away.
"""

from __future__ import annotations

import json

from worlds.search.reasoning import packets


def _tour_plan_served() -> str:
    return json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA) + packets.build_tour_plan_packet(
        expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"], sam_concept_union=["car"],
    )


def test_no_agent_is_told_of_a_critic():
    from worlds.search.llm.compactor import _COMPACT_SYSTEM_PROMPT
    from worlds.search.reasoning.reasoner_agent import _REASONER_SYSTEM_PROMPT

    for text in (_REASONER_SYSTEM_PROMPT, _COMPACT_SYSTEM_PROMPT):
        assert "critic" not in text


def test_expected_sam_classes_is_described_as_the_sweep_checks_it():
    """The sweep intersects a leaf's classes with the classes segmented on its
    referent at the stop (``cross_pollinate``); the guidance says that and no
    more: no "near the referent" radius, no IoU link, no MLLM fallback."""
    served = _tour_plan_served()
    for phrase in ("MLLM", "near the referent"):
        assert phrase not in served, phrase
    assert "segmented on the referent" in served
