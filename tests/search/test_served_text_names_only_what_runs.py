"""What the Examiner and the Judge read names only what the pipeline runs.

No served text describes a role the tree does not run (an MLLM subagent, a
scene scout, a lock or a landing an executor performs) or renders a block
nothing fills (the Examiner's parser decomposition and per-frame attribute
votes always read "(none)"). Vacuity floor: the Examiner's message still
carries the candidate's anchor context and its required predicates, and the
Judge's prompt still names the blocks it reads.
"""

from __future__ import annotations

import json
import re

from worlds.search.reasoning import examiner_agent as ex
from worlds.search.reasoning import judge

RETIRED = ("MLLM", "SUBAGENT", "subagent", "scene-scout", "SCENE SCOUT", "scene scout",
           "lock", "landing", "dwell", "executor", "PARSER DECOMPOSITION", "ATTRIBUTE VOTES",
           "SAM attribute", "attribute votes")


def _retired_in(text: str) -> list[str]:
    return [word for word in RETIRED if re.search(rf"\b{re.escape(word)}\b", text)]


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
    assert not _retired_in(served)
    message = ex._render_bundle_user_message(bundle)
    assert "ANCHOR CONTEXT:\nclass=parking" in message
    assert "REQUIRED PREDICATES:\n  - is a red car parked here?" in message


def test_the_judges_served_text_names_only_what_runs():
    served = judge._JUDGE_SYSTEM_PROMPT + json.dumps(judge._DECISION_SCHEMA_BOTH)
    assert set(_retired_in(served)) <= {"PARSER DECOMPOSITION"}
    for block in ("RUNTIME EXAMINER VERDICTS", "RUNTIME NEIGHBOURS",
                  "CROSS-HYPOTHESIS VERDICT DISAGREEMENTS"):
        assert block in judge._JUDGE_SYSTEM_PROMPT


def test_the_stop_packet_takes_only_the_blocks_the_loop_fills():
    import inspect

    from worlds.search.reasoning.stage_prompts import build_stop_decision_packet

    params = set(inspect.signature(build_stop_decision_packet).parameters)
    assert not params & {"atomic_rollup_by_fid", "scene_scout_by_fid", "mllm_evidence_by_leaf"}
    packet = build_stop_decision_packet(
        stop_id="stop_000", pose_xy=(0.0, 0.0), alt_m=90.0, heading_deg=0.0, step_idx=0,
        observations_with_verdicts=[{"observation": {"target_fid": "buildings_1", "resolved_leaves": [
            {"id": "r0::q1", "text": "is the roof red?", "referent_fid": "buildings_1"}]},
            "verdict": {}}],
        questions=[{"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
                    "referent_fid": "buildings_1"}],
        candidate_fids=["buildings_1"],
        sweep_by_fid={"buildings_1": [{"question_id": "r0::q1", "match_score": 1.0,
                                       "visibility": 0.7, "evidence_summary": "outcome=match"}]},
    )
    assert "sweep qid=r0::q1" in packet and "outcome=match" in packet
    assert not _retired_in(packet)
