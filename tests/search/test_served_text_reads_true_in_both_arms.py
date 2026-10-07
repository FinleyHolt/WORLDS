"""Served text says what the code does, in both arms.

A referent with nothing segmented on it is left to the Examiner, or
unanswered without one; ``_seen_in_call`` is explained wherever the tools
are, to the Reasoners and both Examiners;
a candidate with no sweep record says exactly that; the Judge and the
Examiner read the bearing convention the Reasoners do; the no-Examiner arm
cites what it has; the ladder note says how to re-read what it dropped.
"""

from __future__ import annotations

import json

import pytest

from worlds.search.llm.compactor import _compaction_note
from worlds.search.reasoning import examiner_agent
from worlds.search.reasoning.judge import _JUDGE_SYSTEM_PROMPT
from worlds.search.reasoning.packets import (
    RECORD_EVIDENCE_TOOL,
    SUBMIT_TOUR_PLAN_SCHEMA,
    _render_question_tree_block,
    build_tools_packet,
    for_arm,
)


def _served(obj, examiner_enabled: bool) -> str:
    return json.dumps(for_arm(obj, examiner_enabled))


def test_a_referent_with_nothing_segmented_reads_true_in_each_arm():
    assert "is left to the Examiner" in _served(SUBMIT_TOUR_PLAN_SCHEMA, True)
    assert "is left unanswered" in _served(SUBMIT_TOUR_PLAN_SCHEMA, False)


@pytest.mark.parametrize("examiner_enabled", [True, False])
def test_the_tools_text_explains_seen_in_call(examiner_enabled):
    text = build_tools_packet(examiner_enabled=examiner_enabled)
    assert "_seen_in_call" in text and "stop round" in text


def test_a_candidate_with_no_sweep_record_says_so():
    block = _render_question_tree_block(
        questions=[{"id": "q1", "kind": "leaf", "text": "a red car"}],
        candidate_fids=["buildings_1"], sweep_by_fid={},
    )
    assert "(no sweep record for this candidate yet)" in block
    assert "no evidence" not in block


@pytest.mark.parametrize("examiner_enabled", [True, False])
def test_the_judge_reads_the_bearing_convention(examiner_enabled):
    assert "clockwise from north" in for_arm(_JUDGE_SYSTEM_PROMPT, examiner_enabled)


def test_both_examiners_read_the_bearing_convention():
    assert "clockwise from north" in examiner_agent._EXAMINER_SYSTEM_PROMPT
    assert "clockwise from north" in examiner_agent._VL_EXAMINER_SYSTEM_PROMPT


@pytest.mark.parametrize("prompt", ["_EXAMINER_SYSTEM_PROMPT", "_VL_EXAMINER_SYSTEM_PROMPT"])
def test_both_examiners_read_what_seen_in_call_means(prompt):
    assert "``_seen_in_call: n`` was already returned" in getattr(examiner_agent, prompt)


def test_the_no_examiner_arm_cites_what_it_has():
    served = _served(RECORD_EVIDENCE_TOOL, False)
    cited = served.count("sweep records, segmented objects and graph results")
    assert cited and served.count("sweep records") == cited
    assert "Examiner" not in served


def test_the_ladder_note_says_how_to_re_read_what_it_dropped():
    note = _compaction_note(3, 0, 0)["content"]
    assert note.endswith(
        "Call a lookup tool again to re-read anything dropped; it answers from "
        "the world state as it stands now."
    )
