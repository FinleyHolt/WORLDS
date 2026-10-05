"""The decision the search loop writes is the commit the row reads.

``SearchLoop._write_judge_decision`` stamps ``commit_path`` on the decision
and lands ``flight/commit_decision.json``; ``record.read_commit`` takes that
stamp verbatim. The Judge's own answer reads ``judge``, a deterministic
tier's reads its ``fallback`` string, and no file reads ``none``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from benchmarks.citynav.run_benchmark import record
from worlds.search import SearchLoop
from worlds.search.commit_decision import COMMIT_PATH_NONE, commit_decision_path


def _write(workdir, decision: dict, extension_idx: int = 0) -> dict:
    blocks = SimpleNamespace(
        operator_intel="the red car by the gate",
        parser_decomposition={},
        neighbours_block="",
        alive_reasoner_candidates={0: [{"target_fid": "car_4"}]},
        runtime_examiner_verdicts=[],
    )
    SearchLoop._write_judge_decision(
        workdir=workdir, decision=decision, extension_idx=extension_idx, blocks=blocks,
        candidate_world_xy={"car_4": [12.0, 34.0]},
    )
    return json.loads(commit_decision_path(workdir).read_text())["decision"]


def test_the_judges_own_commit_reads_judge(tmp_path):
    on_disk = _write(tmp_path, {
        "terminal": "submit_final_target", "target_fid": "car_4",
        "rationale": "the one by the gate", "world_xy_resolved": [12.0, 34.0],
    })
    assert on_disk["commit_path"] == "judge" and "fallback" not in on_disk
    assert on_disk["world_xy_resolved"] == [12.0, 34.0]
    assert record.read_commit(tmp_path) == ("car_4", "judge")
    # Each pass leaves its audit copy beside the rolling pointer.
    assert (tmp_path / "flight" / "judge" / "extension_00.json").is_file()


def test_a_deterministic_tier_reads_its_own_name(tmp_path):
    on_disk = _write(tmp_path, {
        "terminal": "submit_final_target", "target_fid": "car_4",
        "fallback": "rank0_consensus",
    }, extension_idx=1)
    assert on_disk["commit_path"] == "rank0_consensus" and on_disk["fallback"] == "rank0_consensus"
    assert record.read_commit(tmp_path) == ("car_4", "rank0_consensus")


def test_a_second_pass_and_a_missing_file_are_no_commit(tmp_path):
    assert record.read_commit(tmp_path) == (None, COMMIT_PATH_NONE)
    on_disk = _write(tmp_path, {"terminal": "request_second_pass", "viewpoints_to_revisit": []})
    assert on_disk["world_xy_resolved"] is None
    assert record.read_commit(tmp_path) == (None, COMMIT_PATH_NONE)
