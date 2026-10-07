"""The no-examiner arm removes exactly the Examiner call.

``examiner_enabled: false`` reaches the loop as ``SEARCH_EXAMINER=0``; at a
stop the loop then pairs every observation with an empty verdict without
calling the Examiner, the stop packet lists the observations under a header
that says no examiner ran (no verdict lines), and the Judge's verdict block
says the same; the graph's deterministic checks run in both arms. With the
flag on, the packet and the call are the headline's. The arm is read off
what reaches the loopback serve.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.run.config import _SCALAR_YAML_TO_ENV, _fmt_env
from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint
from worlds.search.reasoning.judge import JudgeBlocks, build_judge_user_message
from worlds.search.reasoning.packets import build_stop_decision_packet
from worlds.search.search_loop import SearchLoopConfig

LEAF = {"id": "r0::q1", "kind": "leaf", "text": "Is it north of the lot?",
        "referent_fid": "parking_0", "attribute_axis": "spatial_relation",
        "expected_sam_classes": []}
ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}


@pytest.fixture
def graded(engine):
    """``graded(examiner_enabled)``: one stop graded in that arm, a Reasoner
    asking whether the building is north of the lot; the stop's prep and
    the serve."""

    def grade(examiner_enabled: bool):
        loop = engine([map_object("buildings_1", (40, 20)), map_object("parking_0", (10, 20), cls="parking", half=4)],
                      reasoners=[reasoner_record(0, target_noun="building", observations=[ASKED], questions=[LEAF])],
                      cfg=SearchLoopConfig(examiner_enabled=examiner_enabled))
        engine.serve.question, engine.serve.commit_fid = LEAF["text"], "buildings_1"
        prep, _ = grade_stop(loop, TourViewpoint(fid="stop_000", xy=(41.0, 81.0), observations=(ASKED,)),
                             workdir=engine.workdir, step_idx=0)
        return prep, engine.serve

    return grade


def _sweep_line(packet: str) -> str:
    return next(line for line in packet.splitlines() if "sweep qid=r0::q1" in line)


def test_the_flag_reaches_the_loop_from_the_yaml(monkeypatch):
    assert _SCALAR_YAML_TO_ENV["examiner_enabled"] == "SEARCH_EXAMINER"
    monkeypatch.setenv("SEARCH_EXAMINER", _fmt_env(False))
    assert SearchLoopConfig.from_env().examiner_enabled is False
    monkeypatch.setenv("SEARCH_EXAMINER", _fmt_env(True))
    assert SearchLoopConfig.from_env().examiner_enabled is True


def test_off_skips_the_examiner_and_keeps_the_sweep(graded):
    prep, serve = graded(False)
    assert serve.roles() == ["stop_round"]
    assert prep.observations_with_verdicts == [{"observation": ASKED, "verdict": {}}]
    (packet,) = serve.user_texts("stop_round")
    assert "The observations at this stop (no examiner in this arm)" in packet
    assert "relation='north of'" in _sweep_line(packet) and "outcome=match" in _sweep_line(packet)


def test_on_is_the_headline_call(graded):
    prep, serve = graded(True)
    assert serve.roles()[:2] == ["examine", "verdict"] and serve.roles()[-1] == "stop_round"
    (paired,) = prep.observations_with_verdicts
    assert paired["verdict"]["predicates_passed"] == [LEAF["text"]]
    (packet,) = serve.user_texts("stop_round")
    assert "Examiner results on this stop's observations" in packet
    assert "outcome=match" in _sweep_line(packet)


def test_the_packet_lists_observations_without_verdicts():
    entry = {"observation": {"target_fid": "building_1", "resolved_leaves": [
        {"id": "h0.q1", "text": "is the roof red?", "referent_fid": "building_1",
         "attribute_axis": "other", "expected_sam_classes": []}]},
             "verdict": {}}
    kw = dict(stop_id="s", pose_xy=(0.0, 0.0), alt_m=120.0, step_idx=1,
              observations_with_verdicts=[entry], questions=[], candidate_fids=[],
              sweep_by_fid={}, prior_extension_request=None, detections_in_view=[])
    off = build_stop_decision_packet(examiner_enabled=False, **kw)
    assert "listed without verdicts: no examiner runs in this" in off
    assert "The observations at this stop (no examiner in this arm)" in off
    assert "is the roof red?" in off
    assert "predicates_" not in off and "Examiner results" not in off
    on = build_stop_decision_packet(examiner_enabled=True, **kw)
    assert "Examiner verdicts on every object observed at this stop" in on
    assert "Examiner results on this stop's observations" in on
    assert "predicates_passed: []" in on


def test_the_judge_block_says_no_examiner_ran():
    kw = dict(operator_intel="x", reasoners_reading={}, alive_reasoner_candidates={}, neighbours_block="")
    off = build_judge_user_message(JudgeBlocks(examiner_enabled=False, **kw), allow_extension=False,
                                   extensions_so_far=0, max_extensions=0)
    assert "this arm runs no runtime examiner" in off
    on = build_judge_user_message(JudgeBlocks(examiner_enabled=True, **kw), allow_extension=False, extensions_so_far=0, max_extensions=0)
    assert "no runtime examiner verdicts archived this tour" in on


@pytest.mark.parametrize("examiner_enabled", [True, False])
def test_resumed_reasoners_serve_the_loops_arm(engine, examiner_enabled):
    loop = engine([map_object("buildings_1", (40, 20))],
                  reasoners=[reasoner_record(0, target_noun="building", observations=[ASKED], questions=[LEAF])],
                  cfg=SearchLoopConfig(examiner_enabled=examiner_enabled))
    assert loop.state.reasoners[0].examiner_enabled is examiner_enabled


def test_a_resumed_reasoner_is_told_its_concepts_are_the_union(engine):
    loop = engine([map_object("buildings_1", (40, 20))],
                  reasoners=[reasoner_record(0, target_noun="building", observations=[ASKED], questions=[LEAF])])
    seed = " ".join(str(m.get("content")) for m in loop.state.reasoners[0].messages if m.get("role") == "user")
    assert "RESUMED MISSION CONTEXT" in seed
    assert "The concept union the segmenter is prompted with" in seed
    assert "summarized below" not in seed and "Your committed mission intel" not in seed
