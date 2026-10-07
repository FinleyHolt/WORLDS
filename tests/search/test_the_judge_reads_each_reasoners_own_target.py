"""Each Reasoner's pre-flight ranking is read off its own target binding.

``state.last_target_noun`` is one Reasoner's noun. A Reasoner that recorded
no ranking is served to the Judge at the binding its own Interpret plan
names as the target, and the ``preflight_binding`` tier walks that binding
first, whatever noun another Reasoner chose. The record is read as a
resumed flight reads it: written to the compile workdir and read back.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from worlds.search.adjudication import _forced_preflight_choice, _read_pass_inputs
from worlds.search.reasoning.compiler import _finalize_reasoner
from worlds.search.reasoning.workdir import CompileWorkdir


@pytest.fixture
def finalized(tmp_path) -> dict:
    plan = {"target_noun": "industrial building"}
    fin = _finalize_reasoner(1, plan, seed=0)
    fin["_interpret_plan"] = dict(plan)
    fin["tour_plan_receipt"] = {"bindings": [
        {"name": "Holford Drive", "status": "resolved", "candidates": [{"feature_id": "roads_1"}]},
        {"name": "industrial building", "status": "resolved",
         "candidates": [{"feature_id": "buildings_1"}]},
    ]}
    CompileWorkdir(tmp_path, 0).write_one_finalized(fin)
    return json.loads((tmp_path / "compile/turn_0000/finalized/r1.json").read_text())


def _state(finalized):
    return SimpleNamespace(
        _examiner_verdict_archive=[], cross_pollinate_records=[], runtime_graph=None,
        last_intel_text="", last_target_noun="Timet", reasoner_alive_rids={1},
        reasoner_finalized={1: finalized}, reasoner_candidates={},
        judge_extension_count=0, reasoner_questions={},
    )


def test_the_judge_reads_a_no_record_reasoner_at_its_own_target(finalized):
    cands = _read_pass_inputs(_state(finalized)).candidates[1]
    assert [c["target_fid"] for c in cands] == ["buildings_1"]


def test_the_preflight_tier_walks_each_reasoners_own_target_first(finalized):
    choice = _forced_preflight_choice(_state(finalized), {1}, {1: finalized}, lambda fid: (0.0, 0.0))
    assert choice == ("buildings_1", "preflight_binding")
