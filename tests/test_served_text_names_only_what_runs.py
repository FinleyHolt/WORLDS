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
