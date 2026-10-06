"""The prompts a Reasoner or the Examiner is served name only what runs.

A served text that promises a reader which does not exist teaches the
model to write for nobody: ``open_questions`` were filed "for the runtime
scout" no code read, the Stage-1 discriminators fed a "citation gate" that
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
