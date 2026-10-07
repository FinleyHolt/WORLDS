"""Ask keeps a binding candidate only when its ``feature_id`` is one the
Reasoner grounded in Stage 2: an invented id never reaches the receipt,
and a binding left with no candidate is repaired, the repair naming each
dropped id once and where such a binding goes."""

from __future__ import annotations

import copy

from worlds.search.reasoning.ask import run_ask


def _plan(candidates: list[str], fid: str = "buildings_1") -> dict:
    return {
        "resolved_bindings": [{
            "name": "the hall",
            "candidates": [{"feature_id": c, "reason": "r", "co_equal_with_prev": False}
                           for c in candidates],
            "reason": "named",
        }],
        "unresolved_bindings": [],
        "questions": [{
            "id": "q1", "parent_id": "", "kind": "leaf", "text": "is it red?",
            "referent_fid": fid, "attribute_axis": "other",
            "expected_sam_classes": ["building"], "composition_rule": "none",
            "children_weights": {},
        }],
        "observations": [{"target_fid": fid, "question_ids": ["q1"],
                          "priority": 0.9, "intel_target": "the hall"}],
    }


class _Reasoner:
    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.repairs: list[str] = []

    def append_user(self, text: str) -> None:
        pass

    def append_repair(self, message: str) -> None:
        self.repairs.append(message)

    def step_structured(self, schema, *, schema_name):
        return copy.deepcopy(self.replies.pop(0))


def _ask(reasoner: _Reasoner):
    return run_ask(reasoner, grounded={"buildings_0", "buildings_1"}, expected_anchors=["the hall"],
                   sam_concept_union=["building"], rid_tag="r0", examiner_enabled=True)


def _candidate_fids(result) -> list[str]:
    return [c["feature_id"] for b in result.receipt["bindings"] for c in b.get("candidates", [])]


def test_an_invented_candidate_beside_a_grounded_one_is_dropped():
    reasoner = _Reasoner([_plan(["buildings_1", "buildings_99"])])
    result = _ask(reasoner)
    assert _candidate_fids(result) == ["buildings_1"]
    assert reasoner.repairs == []


def test_a_binding_left_with_no_grounded_candidate_is_repaired_naming_each_id_once():
    reasoner = _Reasoner([_plan(["none", "none"]), _plan(["buildings_0"])])
    result = _ask(reasoner)
    (repair,) = reasoner.repairs
    assert "Offending fids: none\n" in repair, repair
    assert "A binding left with no listed candidate moves to ``unresolved_bindings``" in repair
    assert _candidate_fids(result) == ["buildings_0"]


def test_the_offending_list_names_each_id_once():
    bad = _plan(["buildings_7"], fid="buildings_7")
    reasoner = _Reasoner([bad, _plan(["buildings_1"])])
    _ask(reasoner)
    (repair,) = reasoner.repairs
    assert "Offending fids: buildings_7\n" in repair, repair
