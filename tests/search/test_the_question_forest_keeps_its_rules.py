"""Ask's question forest keeps each of its rules, in order.

One forest breaks every rule of ``question_tree.QUESTION_TREE_RULES`` once;
the drops name each reason in the order the rules run (and, within a rule,
the authored order), the survivors are normalised and prefixed with the
Reasoner's tag, and a child whose parent was dropped becomes a root. The
observations cleaner joins the surviving leaves.
"""

from __future__ import annotations

import json

from worlds.search.reasoning.question_tree import (
    QUESTION_TREE_RULES,
    clean_observations,
    validate_question_tree,
)

G = {"buildings_1", "buildings_2"}


def _forest() -> list:
    return [
        {"id": "q1", "parent_id": "", "kind": "leaf", "text": "red?", "referent_fid": "buildings_1",
         "objects_to_mask": ["buildings_2", "buildings_9", "buildings_1"], "attribute_axis": "none",
         "expected_sam_classes": ["car", "", 5]},
        {"id": "c1", "parent_id": "null", "kind": "composition", "text": "both",
         "composition_rule": "weighted_and", "children_weights": {"q2": "0.3", "q3": -1}},
        {"id": "q2", "parent_id": " c1 ", "kind": "leaf", "text": "grey?",
         "referent_fid": "buildings_2", "attribute_axis": "colour"},
        "oops",                                                            # well_formed
        {"id": "q1", "kind": "leaf", "text": "again"},                     # well_formed
        {"id": "x", "kind": "branch", "text": "?"},                        # well_formed
        {"id": "o", "parent_id": "nowhere", "kind": "leaf", "text": "o"},  # parents_resolve
        {"id": "a", "parent_id": "b", "kind": "leaf", "text": "a"},        # acyclic
        {"id": "b", "parent_id": "a", "kind": "leaf", "text": "b"},        # acyclic
        {"id": "q9", "kind": "leaf", "text": "far?", "referent_fid": "buildings_9"},  # fields
        {"id": "c2", "kind": "composition", "text": "xor", "composition_rule": "XOR"},  # fields
        {"id": "q3", "parent_id": "c2", "kind": "leaf", "text": "tall?", "referent_fid": "buildings_1"},
        {"id": "c3", "kind": "composition", "text": "empty", "composition_rule": "OR"},  # children
    ]


def test_every_rule_states_its_purpose_and_runs_in_order():
    assert [r.name for r in QUESTION_TREE_RULES] == [
        "well_formed", "parents_resolve", "acyclic", "fields_fit_the_kind",
        "compositions_have_children", "orphans_are_roots",
    ]
    assert all(r.purpose.strip().endswith(".") for r in QUESTION_TREE_RULES)


def test_each_rule_drops_what_breaks_it_and_keeps_the_rest():
    clean, drops, remap = validate_question_tree(json.dumps(_forest()), grounded_fids=G, rid_tag="r3")
    assert [d["reason"] for d in drops] == [
        "non_dict_entry", "duplicate_id", "invalid_kind",
        "parent_id_unresolved",
        "cycle_in_forest", "cycle_in_forest",
        "objects_to_mask_unresolved", "leaf_referent_fid_not_grounded",
        "composition_missing_or_invalid_rule",
        "composition_no_children",
    ]
    by_id = {n["id"]: n for n in clean}
    assert sorted(by_id) == ["r3::c1", "r3::q1", "r3::q2", "r3::q3"]
    assert remap["q1"] == "r3::q1"
    q1 = by_id["r3::q1"]
    assert (q1["attribute_axis"], q1["expected_sam_classes"]) == ("other", ["car"])
    assert q1["objects_to_mask"] == ["buildings_1", "buildings_2"]
    assert q1["composition_rule"] is None and q1["parent_id"] is None
    c1 = by_id["r3::c1"]
    assert (c1["composition_rule"], c1["children_weights"]) == ("WEIGHTED_AND", {"r3::q2": 0.3})
    assert by_id["r3::q2"]["parent_id"] == "r3::c1"
    assert by_id["r3::q3"]["parent_id"] is None  # its parent c2 was dropped


def test_observations_join_the_surviving_leaves():
    clean, _drops, remap = validate_question_tree(_forest(), grounded_fids=G, rid_tag="r3")
    leaves = {n["id"] for n in clean if n["kind"] == "leaf"}
    obs, drops = clean_observations(
        [{"target_fid": "buildings_1", "question_ids": ["q1", "c1", "q9", "q1"], "priority": "high"},
         {"target_fid": "null", "question_ids": ["q1"]},
         {"target_fid": "buildings_9", "question_ids": ["q1"]},
         {"target_fid": "buildings_2", "question_ids": ["q9"]}],
        grounded_fids=G, valid_leaf_ids=leaves, id_remap=remap, rid_tag="r3",
    )
    assert [(o["target_fid"], o["question_ids"], o["priority"]) for o in obs] == [
        ("buildings_1", ["r3::q1"], 0.5)]
    assert [d["reason"] for d in drops] == [
        "both_target_fid_and_target_pose_null", "target_fid_not_grounded", "empty_question_ids"]
