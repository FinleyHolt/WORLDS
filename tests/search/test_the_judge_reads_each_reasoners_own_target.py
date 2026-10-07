"""Each Reasoner's pre-flight ranking is read off its own target binding.

``state.last_target_noun`` is one Reasoner's noun. A Reasoner that recorded
no ranking is served to the Judge at the binding its own Interpret plan
names as the target, and the ``preflight_binding`` tier walks that binding
first, whatever noun another Reasoner chose.
"""

from __future__ import annotations

from types import SimpleNamespace

from worlds.search.adjudication import _forced_preflight_choice, _read_pass_inputs

FINALIZED = {
    "_interpret_plan": {"target_noun": "industrial building"},
    "tour_plan_receipt": {"bindings": [
        {"name": "Holford Drive", "status": "resolved", "candidates": [{"feature_id": "roads_1"}]},
        {"name": "industrial building", "status": "resolved",
         "candidates": [{"feature_id": "buildings_1"}]},
    ]},
}


def _state():
    return SimpleNamespace(
        _examiner_verdict_archive=[], cross_pollinate_records=[], runtime_graph=None,
        last_intel_text="", last_target_noun="Timet", reasoner_alive_rids={1},
        reasoner_finalized={1: FINALIZED}, reasoner_candidates={},
        judge_extension_count=0, reasoner_questions={},
    )


def test_the_judge_reads_a_no_record_reasoner_at_its_own_target():
    cands = _read_pass_inputs(_state()).candidates[1]
    assert [c["target_fid"] for c in cands] == ["buildings_1"]


def test_the_preflight_tier_walks_each_reasoners_own_target_first():
    choice = _forced_preflight_choice(_state(), {1}, {1: FINALIZED}, lambda fid: (0.0, 0.0))
    assert choice == ("buildings_1", "preflight_binding")
