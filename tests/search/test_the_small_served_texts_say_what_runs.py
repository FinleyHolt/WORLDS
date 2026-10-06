"""The smaller served texts say what runs.

The constrained re-judge read "Extension cap reached (0/0)" and was never
told its ``target_fid`` is closed to the listed fids; the Judge labelled
Reasoners ``h1`` while their question ids read ``r1::``; Inspect's
description promised a ``bbox`` it does not return and left out
``world_xy``; a stop packet's detection row ran "from the stop ground:";
the Judge's extension block asked the Reasoner to resolve "the
question(s) above" over a list of viewpoints; the Interpret schema let a
concept fold "any modifiers" into one string while its rubric allowed one;
Ask quoted the role=anchor segmentation classes it adds to the names to
cover as "Anchor names from your Stage-1 plan"; the summarizer was not
told to keep the instruction, the leaves or the concept union, which live
in packets it summarizes; and Ask said the sweep scores "the relation the
leaf's text names" where it scores a cardinal direction.
"""

from __future__ import annotations

import json

import pytest

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.llm.http import _RawResponse
from worlds.search.llm import compactor
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS
from worlds.search.reasoning import judge, packets
from worlds.search.reasoning.ask import expected_anchor_names


def _flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture
def _prompts_fit(monkeypatch, served_spec):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(compactor, "estimate_input_tokens", lambda messages, model, **_k: 1_000)


def _blocks() -> judge.JudgeBlocks:
    c = {"target_fid": "buildings_1", "rank": 0, "prose_belief": "red",
         "question_verdicts": [{"question_id": "r1::q1", "verdict": "strongly_supports",
                                "evidence": "seen"}]}
    d = dict(c, question_verdicts=[{"question_id": "r1::q1", "verdict": "weakly_contradicts",
                                    "evidence": "not seen"}])
    return judge.JudgeBlocks(operator_intel="the red roof", reasoners_reading={},
                             neighbours_block="", alive_reasoner_candidates={1: [c], 2: [d]})


def test_the_constrained_rejudge_is_told_its_target_is_closed(monkeypatch, _prompts_fit):
    bodies: list[dict] = []

    def transport(_url, _key, **body):
        bodies.append(body)
        return _RawResponse({"choices": [{"message": {"content": json.dumps(
            {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"})},
            "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    monkeypatch.setattr(reasoner_agent, "chat_completions_raw", transport)
    judge.run_judge(blocks=_blocks(), vllm_url="u", api_key="k", model="m", allow_extension=False,
                    extensions_so_far=0, max_extensions=0, forced_target_enum=["buildings_2", "buildings_1"])
    message = _flat(bodies[0]["messages"][1]["content"])
    assert "Extension cap reached (0/0)" not in message
    assert "commit one of the listed fids: buildings_1, buildings_2" in message


def test_the_judge_labels_a_reasoner_as_its_question_ids_do():
    message = judge.build_judge_user_message(
        _blocks(), allow_extension=True, extensions_so_far=0, max_extensions=2)
    assert "\n  r1:\n" in message and "\n  r2:\n" in message
    assert "  h1:" not in message and "h2:" not in message
    assert "If h0 says" not in judge._JUDGE_SYSTEM_PROMPT


def test_inspects_description_names_what_it_returns():
    (inspect,) = [t for t in OPENAI_GRAPH_TOOLS if t["function"]["name"] == "get_feature_context"]
    description = inspect["function"]["description"]
    assert "bbox" not in description and "`world_xy`" in description


def _stop(rows=None, request=None) -> str:
    return packets.build_stop_decision_packet(
        stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
        observations_with_verdicts=[], detections_in_view=rows, prior_extension_request=request)


def test_a_detection_rows_ground_reads_as_its_own_clause():
    packet = _stop(rows=[{"fid": "detected_0", "label": "car", "confidence": 0.9,
                          "world_xy": (1.0, 2.0), "distance_m": 6.0, "bearing_deg": 0.0,
                          "ground": "11 m west of roads_1"}])
    assert "0 deg from the stop; ground: 11 m west of roads_1" in packet


def test_the_extension_block_names_viewpoints_not_questions():
    packet = _stop(request={"round": 1, "reason": "look",
                            "viewpoints_to_revisit": [{"target_fid": "detected_0", "rationale": "red?"}]})
    assert "question(s) above" not in packet
    assert "Focus your reading of this stop on the viewpoints above." in packet


def test_a_concept_is_one_noun_phrase_with_at_most_one_modifier():
    item = packets.INTERPRET_PLAN_SCHEMA["properties"]["sam_concepts"]["items"]
    assert item["properties"]["class"]["description"] == (
        "One noun phrase: a head noun with at most one modifier; SAM-segmentable; "
        "never a proper name.")


def test_ask_names_where_each_name_to_cover_comes_from():
    plan = {"target_noun": "red car", "anchors": [{"name_or_concept": "Holford Drive"}],
            "sam_concepts": [{"class": "red car", "role": "target"},
                             {"class": "parking garage", "role": "anchor"}]}
    names = expected_anchor_names(plan)
    assert names == ["red car", "Holford Drive", "parking garage"]
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=names, grounded_feature_ids=["buildings_1"], sam_concept_union=["red car"]))
    assert "Anchor names from your Stage-1 plan" not in ask
    assert ("Names to cover: target_noun, your Stage-1 anchors, and your role=anchor "
            "sam_concepts.") in ask
    assert ("A segmentation class with no map feature at preflight goes in "
            "unresolved_bindings ('segmentation class; observed at the stops').") in ask


def test_the_summarizer_keeps_what_the_packets_it_summarizes_carry():
    prompt = _flat(compactor._COMPACT_SYSTEM_PROMPT).lower()
    for kept in ("the operator instruction verbatim",
                 "the leaf ids with text and referent_fid", "the sam concept union"):
        assert kept in prompt, kept


def test_ask_says_the_sweep_scores_a_cardinal_direction():
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"]))
    assert "for the relation the leaf's text names" not in ask
    assert "cardinal direction" in ask and "graph positions" in ask


def test_ask_says_the_sweep_checks_the_referent_and_the_examiner_reads_the_text():
    """The Examiner is shown the observation's target and the leaf's text,
    never the leaf's ``referent_fid``; the sweep reads the referent."""
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"]))
    assert "examiner grounds against" not in ask
    assert "the sweep checks it" in ask
    assert ("The Examiner reads the leaf's text over the observation's target, "
            "so name the object in the text.") in ask


def test_the_tile_summary_counts_only_a_building_the_map_names():
    """The bake names an unnamed building ``Building [<fid>]``; that
    placeholder is not a name the Interpret packet counts."""
    from worlds.search.reasoning.interpret import build_tile_summary
    from worlds.sws.graph import build_object_graph

    def block(r0: int, c0: int) -> list[list[int]]:
        return [[r, c] for r in range(r0, r0 + 3) for c in range(c0, c0 + 3)]

    features = {
        "buildings": [{"cells": block(2, 2), "building": "yes", "name": "Oak House"},
                      {"cells": block(10, 10), "building": "yes"},
                      {"cells": block(20, 20), "building": "garage"}],
        "roads": [{"cells": [[30, c] for c in range(40)], "highway": "residential",
                   "name": "Oak Street"}],
    }
    graph = build_object_graph(features, cell_size_m=2.0, grid_shape=(40, 40))
    assert graph.nodes["buildings_1"].name == "Building [buildings_1]"
    summary = build_tile_summary(grid_shape=(40, 40), inp_features=features, tile_name="t::named",
                                 graph=graph, cell_size_m=2.0)
    assert "buildings(1 named / 3 total)" in summary and "roads(1 named / 1 total)" in summary


def test_the_examiner_is_told_its_views_are_north_up_and_its_memory_names_no_stop():
    """The marked views are crops of the stop's north-up nadir frame. The
    memory block lists each candidate's predicates, never a stop; and no
    cache replays the Examiner's queries."""
    from worlds.search.reasoning import examiner_agent as ex

    assert "a north-up nadir crop (the top of each image is north)" in _flat(
        ex._VL_EXAMINER_SYSTEM_PROMPT)
    memory = ex.ExaminerMemory()
    memory.update_from_verdict(ex.ExaminerVerdict(
        candidate_fid="buildings_1", predicates_passed=["brown roof?"], predicates_failed=[],
        predicates_unknown=[], confidence=0.8, reasoning="seen"),
        required_predicates=["brown roof?"], step_idx=2)
    assert "stop" not in memory.cache_view("buildings_2")
    for prompt in (ex._EXAMINER_SYSTEM_PROMPT, ex._VL_EXAMINER_SYSTEM_PROMPT):
        assert "cache replays" not in _flat(prompt) and "stop N-2" not in prompt


def test_ask_says_the_tour_covers_every_leaf_along_the_shortest_open_path():
    """The cover's CP-SAT model minimises the open path's length with every
    request covered; it does not minimise the stop count."""
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"])
        + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA))
    assert "fewest" not in ask
    assert "covers all your leaves along the shortest open path from the start" in ask
    assert "covers them all along the shortest open path from the start" in ask


def test_interpret_asks_for_anchor_names_verbatim_only():
    """"In full" and "verbatim" disagree when the operator abbreviates; Find
    expands abbreviations, so the name is copied as the operator wrote it."""
    packet = _flat(packets._INTERPRET_TAIL)
    assert "in full" not in packet
    assert "Anchor names: write each proper name in ``name_or_concept`` verbatim from the operator instruction." in packet


def test_the_stop_packet_says_it_lists_every_observation_at_the_stop():
    """The packet lists every object observed at the stop, another
    Reasoner's included, and shows no heading beside its north-up evidence."""
    asked = {"target_fid": "buildings_2", "question_ids": ["r1::q1"]}
    for examiner in (True, False):
        packet = _flat(packets.build_stop_decision_packet(
            stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
            observations_with_verdicts=[{"observation": asked, "verdict": {}}],
            examiner_enabled=examiner))
        assert "heading" not in packet
        for claim in ("YOU asked about", "YOU planned", "on your observations", "Your observations"):
            assert claim not in packet, claim
        assert "every object observed at this stop" in packet


def test_the_examiner_is_told_it_sees_one_marked_view():
    """A stop keeps one frame, so the Examiner is shown at most one view."""
    from worlds.search.reasoning import examiner_agent as ex

    prompt = _flat(ex._VL_EXAMINER_SYSTEM_PROMPT)
    assert "one or more marked views" not in prompt
    assert "You see a marked view of the candidate's ground" in prompt
