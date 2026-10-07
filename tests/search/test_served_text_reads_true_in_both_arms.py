"""Served text says what the code does, in both arms.

A referent with nothing segmented on it is left to the Examiner, or
unanswered without one; ``_seen_in_call`` is explained wherever the tools
are, to the Reasoners and both Examiners;
a candidate with no sweep record says exactly that; the Judge and the
Examiner read the bearing convention the Reasoners do; the no-Examiner arm
cites what it has; the ladder note says how to re-read what it dropped.
Ground says the stop rounds and the Judge pick the target; Ask holds a
leaf's referent to the ids grounded in Stage 2; Find's fuzzy retry fires
when no row passes every filter of an unanchored query; segmentation runs
at every stop; ``prior_confirmed`` rows are map features, never detections.
"""

from __future__ import annotations

import json

import pytest

from worlds.search.llm.compactor import _compaction_note
from worlds.search.reasoning import examiner_agent
from worlds.search.reasoning.judge import _JUDGE_SYSTEM_PROMPT
from worlds.search.llm.tools.schemas import TOOL_SCHEMAS
from worlds.search.reasoning.packets import (
    _INTEL_PREAMBLE,
    _RECEIPT_PREAMBLE,
    _STOP_DECISION_HEADER_TAIL,
    _TOUR_PLAN_RUBRIC,
    INTERPRET_PLAN_SCHEMA,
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


@pytest.mark.parametrize("examiner_enabled", [True, False])
def test_ground_says_the_stop_rounds_and_the_judge_pick_the_target(examiner_enabled):
    text = " ".join(build_tools_packet(examiner_enabled=examiner_enabled).split())
    assert "(no map feature fits the target)" in text
    assert "the stop rounds and the Judge pick the target" in text


def test_ask_holds_a_leafs_referent_to_the_grounded_ids():
    for text in (json.dumps(SUBMIT_TOUR_PLAN_SCHEMA), _TOUR_PLAN_RUBRIC, _RECEIPT_PREAMBLE):
        assert "runtime graph must carry the fid" not in " ".join(text.split())
    assert "``referent_fid`` and ``target_fid`` values" in " ".join(_RECEIPT_PREAMBLE.split())


def test_find_says_when_its_fuzzy_retry_fires():
    (find,) = [t for t in TOOL_SCHEMAS if t["name"] == "search_features"]
    query = find["input_schema"]["properties"]["query"]["description"]
    assert "When no row passes every filter and no anchor is given" in query


def test_segmentation_is_said_to_run_at_every_stop():
    served = _INTEL_PREAMBLE + json.dumps(INTERPRET_PLAN_SCHEMA)
    assert "over the tile" not in served and "single SAM pass" not in served
    assert "at every tour stop" in served


def test_prior_confirmed_is_never_said_to_reach_detections():
    for text in (examiner_agent._EXAMINER_SYSTEM_PROMPT, examiner_agent._VL_EXAMINER_SYSTEM_PROMPT,
                 _STOP_DECISION_HEADER_TAIL):
        assert "``provenance_filter=runtime`` / ``prior_confirmed``" not in " ".join(text.split())
