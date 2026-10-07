"""Every text a model is served names only what the pipeline runs.

The Reasoner's packets and system prompt, the Examiner's prompts and
bundle, the Judge's prompt and schemas, the summariser's prompt and Inspect's
description each name only a component, field or reader the code has, and
each still says what does happen.
"""

from __future__ import annotations

import json
import re

import pytest

from worlds.llm.http import _response_namespace
from worlds.search.llm import compactor
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS
from worlds.search.reasoning import examiner_agent as ex
from worlds.search.reasoning import judge, packets
from worlds.search.reasoning.ask import expected_anchor_names


NOT_RUN = ("MLLM", "lock", "landing", "executor", "attribute votes")


def _not_run_in(text: str) -> list[str]:
    return [word for word in NOT_RUN if re.search(rf"\b{re.escape(word)}\b", text)]


def test_the_examiners_served_text_names_only_what_runs():
    bundle = ex.ExaminerBundle(
        operator_intel="the red car", candidate_fid="parking_3",
        candidate_anchor_summary="class=parking, world_xy=(1.0, 2.0)",
        required_predicates=["is a red car parked here?"], cache_view="  (no prior stops)",
        stop_id="stop_000",
    )
    served = "\n".join((
        ex._EXAMINER_SYSTEM_PROMPT, ex._VL_EXAMINER_SYSTEM_PROMPT,
        ex._render_bundle_user_message(bundle),
        ex._build_verdict_commit_packet(candidate_fid="parking_3",
                                        required_predicates=bundle.required_predicates),
        json.dumps(ex._EXAMINER_VERDICT_SCHEMA),
    ))
    assert not _not_run_in(served)
    message = ex._render_bundle_user_message(bundle)
    assert "ANCHOR CONTEXT:\nclass=parking" in message
    assert "REQUIRED PREDICATES:\n  - is a red car parked here?" in message


def test_the_judges_served_text_names_only_what_runs():
    served = judge._JUDGE_SYSTEM_PROMPT + json.dumps(judge._DECISION_SCHEMA_BOTH)
    assert not _not_run_in(served)
    for block in ("RUNTIME EXAMINER VERDICTS", "RUNTIME NEIGHBOURS",
                  "ALIVE HYPOTHESES' RANKED CANDIDATE LISTS"):
        assert block in judge._JUDGE_SYSTEM_PROMPT


def test_both_reasoners_ranked_lists_reach_the_judge():
    """Two Reasoners scoring the same candidate's leaf oppositely reach the
    Judge as their two ranked lists."""
    def ranked(rid: int, verdict: str) -> list[dict]:
        return [{"target_fid": "buildings_1", "rank": 0, "prose_belief": "the red roof",
                 "question_verdicts": [{"question_id": f"r{rid}::q1", "verdict": verdict,
                                        "evidence": f"r{rid} saw it"}]}]

    blocks = judge.JudgeBlocks(
        operator_intel="the garage with the red roof", reasoners_reading={0: "garage", 1: "garage"},
        alive_reasoner_candidates={0: ranked(0, "strongly_supports"),
                                   1: ranked(1, "strongly_contradicts")},
        neighbours_block="  (none)", examiner_enabled=True)
    message = judge.build_judge_user_message(blocks, allow_extension=True,
                                             extensions_so_far=0, max_extensions=2)
    assert "r0::q1: strongly_supports :: r0 saw it" in message
    assert "r1::q1: strongly_contradicts :: r1 saw it" in message


def test_the_stop_packet_takes_only_the_blocks_the_loop_fills():
    from worlds.search.reasoning.packets import build_stop_decision_packet

    packet = build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=0,
        observations_with_verdicts=[{"observation": {"target_fid": "buildings_1", "resolved_leaves": [
            {"id": "r0::q1", "text": "is the roof red?", "referent_fid": "buildings_1",
             "attribute_axis": "other", "expected_sam_classes": []}]},
            "verdict": {}}],
        questions=[{"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
                    "referent_fid": "buildings_1"}],
        candidate_fids=["buildings_1"],
        sweep_by_fid={"buildings_1": [{"question_id": "r0::q1", "match_score": 1.0,
                                       "visibility": 0.7, "evidence_summary": "outcome=match"}]}, examiner_enabled=True, prior_extension_request=None, detections_in_view=[],
    )
    assert "sweep qid=r0::q1" in packet and "outcome=match" in packet
    assert not _not_run_in(packet)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _judge_served() -> str:
    blocks = judge.JudgeBlocks(
        operator_intel="the red car", reasoners_reading={0: "car; beside Timet"},
        alive_reasoner_candidates={0: [{"target_fid": "buildings_1", "rank": 0,
                                        "prose_belief": "named", "source": "preflight_resolution"}]},
        neighbours_block="  (none)", examiner_enabled=True)
    return _flat(judge._JUDGE_SYSTEM_PROMPT + judge.build_judge_user_message(
        blocks, allow_extension=True, extensions_so_far=0, max_extensions=2))


def test_ground_says_the_compile_keeps_the_first_plans_to_finish():
    tools = _flat(packets.build_tools_packet(examiner_enabled=True))
    assert "the compile keeps the first plans to finish and cancels the rest" in tools


def test_ask_names_the_concept_union_as_what_it_is():
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"], examiner_enabled=True)
        + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA))
    assert "the concept union (every Reasoner's Stage-1 ``sam_concepts``, pooled)" in ask


def test_record_evidence_says_late_evidence_can_dethrone_an_early_winner():
    description = packets.RECORD_EVIDENCE_TOOL["function"]["description"]
    assert "per-stop lock" not in description and "tour-tail" not in description
    assert "late evidence can dethrone an early winner" in description


def test_the_judge_reads_only_what_it_is_given():
    served = _judge_served()
    for stale in ("parser", "ObjectGraph", "next turn", "Stage-2"):
        assert stale not in served, stale
    for said in ("REASONERS' READING", "Structured World State neighbours",
                 "or its preflight ranking when it recorded none",
                 "Reply with the JSON object the schema requires, after </think>."):
        assert said in served, said


def test_interpret_names_what_the_stops_and_the_judge_are_for():
    intel = _flat(packets.build_intel_packet("find the red car", "grid 10x10", examiner_enabled=True))
    assert "Forcing one guess here does at parse time what the stops and the Judge are for." in intel


def _tour_plan_served() -> str:
    return json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA) + packets.build_tour_plan_packet(
        expected_anchors=["the red car"], grounded_feature_ids=["buildings_0"], sam_concept_union=["car"], examiner_enabled=True,
    )


def test_no_agent_is_told_of_a_critic():
    from worlds.search.llm.compactor import _COMPACT_SYSTEM_PROMPT
    from worlds.search.reasoning.reasoner_agent import _REASONER_SYSTEM_PROMPT

    for text in (_REASONER_SYSTEM_PROMPT, _COMPACT_SYSTEM_PROMPT):
        assert "critic" not in text


def test_expected_sam_classes_is_described_as_the_sweep_checks_it():
    """The sweep intersects a leaf's classes with the classes segmented on its
    referent at the stop (``cross_pollinate``); the guidance says that, with
    no "near the referent" radius and no MLLM fallback."""
    served = _tour_plan_served()
    for phrase in ("MLLM", "near the referent"):
        assert phrase not in served, phrase
    assert "segmented on the referent" in served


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
                             neighbours_block="", alive_reasoner_candidates={1: [c], 2: [d]}, examiner_enabled=True)


def test_the_constrained_rejudge_is_told_its_target_is_closed(monkeypatch, _prompts_fit):
    bodies: list[dict] = []

    def transport(_url, _key, **body):
        bodies.append(body)
        return _response_namespace({"choices": [{"message": {"content": json.dumps(
            {"terminal": "submit_final_target", "target_fid": "buildings_1", "rationale": "r"})},
            "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    monkeypatch.setattr(judge, "chat_completions_raw", transport)
    judge.run_judge(blocks=_blocks(), vllm_url="u", api_key="k", model="m", allow_extension=False,
                    extensions_so_far=0, max_extensions=0, forced_target_enum=["buildings_2", "buildings_1"])
    message = _flat(bodies[0]["messages"][1]["content"])
    assert "Extension cap reached (0/0)" not in message
    assert "commit one of the listed fids: buildings_1, buildings_2" in message


def test_the_judge_labels_a_reasoner_as_its_question_ids_do():
    message = judge.build_judge_user_message(
        _blocks(), allow_extension=True, extensions_so_far=0, max_extensions=2)
    assert "\n  r1:\n" in message and "\n  r2:\n" in message


def test_inspects_description_names_what_it_returns():
    (inspect,) = [t for t in OPENAI_GRAPH_TOOLS if t["function"]["name"] == "get_feature_context"]
    description = inspect["function"]["description"]
    assert "bbox" not in description and "`world_xy`" in description


def _stop(rows=None, request=None) -> str:
    return packets.build_stop_decision_packet(
        stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
        observations_with_verdicts=[], detections_in_view=rows, prior_extension_request=request, examiner_enabled=True, questions=[], candidate_fids=[], sweep_by_fid={})


def test_a_detection_rows_ground_reads_as_its_own_clause():
    packet = _stop(rows=[{"fid": "detected_0", "label": "car", "confidence": 0.9,
                          "world_xy": (1.0, 2.0), "distance_m": 6.0, "bearing_deg": 0.0,
                          "ground": "11 m west of roads_1"}])
    assert "0 deg from the stop; ground: 11 m west of roads_1" in packet


def test_the_extension_block_names_viewpoints_not_questions():
    packet = _stop(request={"round": 1, "reason": "look",
                            "viewpoints_to_revisit": [{"target_fid": "detected_0", "rationale": "red?"}]})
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
        expected_anchors=names, grounded_feature_ids=["buildings_1"], sam_concept_union=["red car"], examiner_enabled=True))
    assert ("Names to cover: target_noun, your Stage-1 anchors, and your role=anchor "
            "sam_concepts.") in ask
    assert "A segmentation class with no map feature at preflight goes in unresolved_bindings" in ask


def test_the_summarizer_keeps_what_the_packets_it_summarizes_carry():
    prompt = _flat(compactor._COMPACT_SYSTEM_PROMPT).lower()
    for kept in ("the operator instruction verbatim",
                 "the leaf ids with text and referent_fid", "the sam concept union"):
        assert kept in prompt, kept


def test_ask_says_the_sweep_scores_a_cardinal_direction():
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"], examiner_enabled=True))
    assert "cardinal direction" in ask and "graph positions" in ask


def test_ask_says_the_sweep_checks_the_referent_and_the_examiner_reads_the_text():
    """The Examiner is shown the observation's target and the leaf's text,
    never the leaf's ``referent_fid``; the sweep reads the referent."""
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"], examiner_enabled=True))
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
    summary = build_tile_summary(grid_shape=(40, 40), graph=graph, cell_size_m=2.0)
    assert "buildings(1 named / 3 total)" in summary and "roads(1 named / 1 total)" in summary
    assert summary.startswith("Tile: 40x40 cells, 2.0m each\n")


def test_the_examiner_is_told_its_views_are_north_up_and_its_memory_names_no_stop():
    """The marked views are crops of the stop's north-up nadir frame. The
    memory block lists each candidate's predicates, never a stop."""
    assert "a north-up nadir crop (the top of each image is north)" in _flat(
        ex._VL_EXAMINER_SYSTEM_PROMPT)
    memory = ex.ExaminerMemory()
    memory.update_from_verdict(ex.ExaminerVerdict(
        candidate_fid="buildings_1", predicates_passed=["brown roof?"], predicates_failed=[],
        predicates_unknown=[], confidence=0.8, reasoning="seen"))
    assert "stop" not in memory.cache_view("buildings_2")


def test_ask_says_the_tour_covers_every_leaf_along_the_shortest_open_path():
    """The cover's CP-SAT model minimises the open path's length with every
    request covered; it does not minimise the stop count."""
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["car"], grounded_feature_ids=["buildings_1"], sam_concept_union=["car"], examiner_enabled=True)
        + json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA))
    assert "covers all your leaves along the shortest open path from the start" in ask
    assert "covers them all along the shortest open path from the start" in ask


def test_interpret_asks_for_anchor_names_verbatim_only():
    """"In full" and "verbatim" disagree when the operator abbreviates; Find
    expands abbreviations, so the name is copied as the operator wrote it."""
    packet = _flat(packets._INTERPRET_TAIL)
    assert "Anchor names: write each proper name in ``name_or_concept`` verbatim from the operator instruction." in packet


def test_the_stop_packet_says_it_lists_every_observation_at_the_stop():
    """The packet lists every object observed at the stop, another
    Reasoner's included, and shows no heading beside its north-up evidence."""
    asked = {"target_fid": "buildings_2", "question_ids": ["r1::q1"]}
    for examiner in (True, False):
        packet = _flat(packets.build_stop_decision_packet(
            stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
            observations_with_verdicts=[{"observation": asked, "verdict": {}}],
            examiner_enabled=examiner, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[]))
        assert "heading" not in packet
        assert "every object observed at this stop" in packet


def test_the_examiner_is_told_it_sees_one_marked_view():
    """A stop keeps one frame, so the Examiner is shown at most one view."""
    prompt = _flat(ex._VL_EXAMINER_SYSTEM_PROMPT)
    assert "You see a marked view of the candidate's ground" in prompt


def test_the_examples_use_parts_the_rig_reads_reliably():
    """The rig calls wall colour unreliable, so no example names a wall."""
    served = (packets.build_intel_packet("find the red car", "grid 10x10", examiner_enabled=True)
              + json.dumps(packets.INTERPRET_PLAN_SCHEMA) + _tour_plan_served())
    assert not re.search(r"\bwalls?\b", served)


def test_the_composition_schema_promises_no_scoring():
    props = packets.SUBMIT_TOUR_PLAN_SCHEMA["properties"]["questions"]["items"]["properties"]
    rule, weights = props["composition_rule"]["description"], props["children_weights"]["description"]
    assert "score" not in rule and "blend" not in rule and "every child must hold" in rule
    assert "normalis" not in weights


def test_the_stop_packet_says_a_judge_look_lists_neither_leaves_nor_ids():
    for examiner in (True, False):
        packet = _flat(packets.build_stop_decision_packet(
            stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
            observations_with_verdicts=[], examiner_enabled=examiner, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[]))
        assert "a look the Judge asked for lists neither" in packet, examiner


def test_an_unresolved_binding_reason_is_described_as_what_was_tried():
    """The packet refuses a bare "no match found" reason; the schema's own
    description asks for the attempts and what each returned."""
    reason = packets._RECEIPT_BINDINGS_PROPERTIES["unresolved_bindings"]["items"]["properties"]["reason"]
    assert "no matching OSM feature" not in reason["description"]
    assert "What you tried and what each attempt returned" in reason["description"]


def test_the_sweep_and_the_stop_packet_name_the_classes_segmented_at_the_stop():
    """The sweep reads the stop's masks on the referent, never a marked view."""
    for examiner in (True, False):
        ask = _flat(json.dumps(packets.SUBMIT_TOUR_PLAN_SCHEMA))
        stop = _flat(packets.build_stop_decision_packet(
            stop_id="stop_001", pose_xy=(0.0, 0.0), alt_m=90.0, step_idx=3,
            observations_with_verdicts=[], examiner_enabled=examiner, questions=[], candidate_fids=[], sweep_by_fid={}, prior_extension_request=None, detections_in_view=[]))
        assert "marked view" not in ask and "segmented on the referent (``referent_fid``) at that stop" in ask
        assert "segmented classes marked" not in stop and "the segmented classes on the referent" in stop


def test_interpret_says_one_of_several_reasoners():
    served = _flat(packets.build_intel_packet("the red car", "", examiner_enabled=True))
    assert "one of N reasoners" not in served and "one of several reasoners" in served


def test_find_says_its_text_search_covers_names_and_tag_values_of_both_sources():
    (search,) = [t for t in OPENAI_GRAPH_TOOLS if t["function"]["name"] == "search_features"]
    query = search["function"]["parameters"]["properties"]["query"]["description"]
    assert query.startswith(
        "Text search across names and tag values (map features and detected objects). ")


def test_every_unresolved_reason_the_packets_describe_names_what_was_tried():
    """Ground and Ask ask the same of an unresolved reason as the schema: no
    sentence hands over a short or fixed reason that names no attempt."""
    tools = _flat(packets.build_tools_packet(examiner_enabled=True))
    ask = _flat(packets.build_tour_plan_packet(
        expected_anchors=["red car"], grounded_feature_ids=["buildings_1"],
        sam_concept_union=["red car"], examiner_enabled=True))
    assert "short narrative reason" not in tools
    assert "its reason naming what you searched and what each search returned" in tools
    assert "'segmentation class; observed at the stops'" not in ask
    assert "searched <class> by name and by category; no map feature; observed at the stops" in ask


def test_the_binding_reason_rule_cites_no_feature_id_in_its_own_example():
    """Ask tells the model to cite no feature id in a binding's reason; its
    example obeys the rule it illustrates."""
    rule = packets._RECEIPT_PREAMBLE.split("``resolved_bindings[i].reason``", 1)[1]
    rule = rule.split("  - ", 1)[0]
    assert "Do NOT cite feature ids" in rule
    assert not re.search(r"\b[a-z]+_\d+\b", rule), rule
