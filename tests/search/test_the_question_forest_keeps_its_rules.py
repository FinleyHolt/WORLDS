"""Ask's question forest keeps each of its rules, in order.

One forest breaks every rule of ``question_tree.QUESTION_TREE_RULES`` once;
the drops name each reason in the order the rules run (and, within a rule,
the authored order), the survivors are normalised and prefixed with the
Reasoner's tag, and a child whose parent was dropped becomes a root. Each
kind keeps only its own fields, normalised: what the sweep scores a leaf by
(its referent and axis) and how a composition joins its children. The
observations cleaner joins the surviving leaves, each observation over a
grounded object or a pose.
"""

from __future__ import annotations

import json

from worlds.search.reasoning.question_tree import (
    clean_observations,
    validate_question_tree,
)

G = {"buildings_1", "buildings_2"}


def _forest() -> list:
    return [
        {"id": "q1", "parent_id": "", "kind": "leaf", "text": "red?", "referent_fid": "buildings_1",
         "attribute_axis": "none", "expected_sam_classes": ["car", "", 5]},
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


def test_each_rule_drops_what_breaks_it_and_keeps_the_rest():
    clean, drops, remap = validate_question_tree(json.dumps(_forest()), grounded_fids=G, rid_tag="r3")
    assert [d["reason"] for d in drops] == [
        "non_dict_entry", "duplicate_id", "invalid_kind",
        "parent_id_unresolved",
        "cycle_in_forest", "cycle_in_forest",
        "leaf_referent_fid_not_grounded",
        "composition_missing_or_invalid_rule",
        "composition_no_children",
    ]
    by_id = {n["id"]: n for n in clean}
    assert sorted(by_id) == ["r3::c1", "r3::q1", "r3::q2", "r3::q3"]
    assert remap["q1"] == "r3::q1"
    q1 = by_id["r3::q1"]
    assert (q1["attribute_axis"], q1["expected_sam_classes"]) == ("other", ["car"])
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
        "no_target_fid", "target_fid_not_grounded", "empty_question_ids"]


def test_each_kind_keeps_only_its_own_fields_normalised():
    """A leaf keeps its referent (trimmed) and an axis from the closed set
    (anything else, or none, is ``other``); a composition keeps its rule
    (case-folded) and its non-negative weights, and none of a leaf's fields.
    A WEIGHTED_AND with no weight left is dropped and its child becomes a
    root; another rule needs no weights, and weights not keyed by child are
    none."""
    clean, drops, _ = validate_question_tree([
        {"id": "c1", "kind": "composition", "text": "all of them", "composition_rule": " and ",
         "children_weights": {"q1": 0.0, "q3": -2, "q2": 1}, "referent_fid": "buildings_1",
         "attribute_axis": "class", "expected_sam_classes": ["car"]},
        {"id": "c2", "kind": "composition", "text": "weighed", "composition_rule": "Weighted_And",
         "children_weights": {"q4": -1, "q5": "heavy"}},
        {"id": "c3", "kind": "composition", "text": "either", "composition_rule": "OR",
         "children_weights": ["q5"]},
        {"id": "q1", "parent_id": "c1", "kind": "leaf", "text": "red?", "referent_fid": " buildings_1 ",
         "attribute_axis": " colour "},
        {"id": "q2", "parent_id": "c1", "kind": "leaf", "text": "rough?", "referent_fid": "buildings_2",
         "attribute_axis": "texture"},
        {"id": "q4", "parent_id": "c2", "kind": "leaf", "text": "a shed?", "referent_fid": "buildings_2"},
        {"id": "q5", "parent_id": "c3", "kind": "leaf", "text": "by the road?", "referent_fid": "buildings_1",
         "attribute_axis": "spatial_relation", "composition_rule": "AND", "children_weights": {"x": 1}},
    ], grounded_fids=G, rid_tag="r3")
    assert [d["reason"] for d in drops] == ["weighted_and_missing_children_weights"]
    by_id = {n["id"]: n for n in clean}
    assert sorted(by_id) == ["r3::c1", "r3::c3", "r3::q1", "r3::q2", "r3::q4", "r3::q5"]

    c1 = by_id["r3::c1"]
    assert (c1["composition_rule"], c1["children_weights"]) == ("AND", {"r3::q1": 0.0, "r3::q2": 1.0})
    assert (c1["referent_fid"], c1["attribute_axis"], c1["expected_sam_classes"]) == (None, None, [])
    assert (by_id["r3::c3"]["composition_rule"], by_id["r3::c3"]["children_weights"]) == ("OR", None)

    leaves = {nid: (n["referent_fid"], n["attribute_axis"], n["parent_id"], n["composition_rule"],
                    n["children_weights"]) for nid, n in by_id.items() if n["kind"] == "leaf"}
    assert leaves == {
        "r3::q1": ("buildings_1", "colour", "r3::c1", None, None),
        "r3::q2": ("buildings_2", "other", "r3::c1", None, None),
        "r3::q4": ("buildings_2", "other", None, None, None),  # its WEIGHTED_AND parent dropped
        "r3::q5": ("buildings_1", "spatial_relation", "r3::c3", None, None),
    }


def test_an_observation_names_its_object_and_the_leaves_it_answers():
    """An observation keeps its grounded object (trimmed), the surviving
    leaves it names (once each, prefixed), a priority clamped to [0, 1] (0.5
    when it is not a number) and its intel trimmed, and nothing else; one
    with no object (a pose names none), or no surviving leaf, drops, and so
    does an entry that is not an object. An array sent as a JSON string is
    read as the array."""
    clean, _drops, remap = validate_question_tree(_forest(), grounded_fids=G, rid_tag="r3")
    leaves = {n["id"] for n in clean if n["kind"] == "leaf"}
    observations = [
        {"target_fid": " buildings_1 ", "question_ids": [" q1 ", "q1", "q2", 7], "priority": 7,
         "intel_target": "  the red car  "},
        {"target_fid": "buildings_2", "question_ids": ["q2"], "priority": "0.25"},
        {"target_fid": "", "target_pose": [1, 2], "question_ids": ["q1"]},
        {"target_fid": "buildings_1", "question_ids": "q1"},
        "a stop over the lot",
        {"target_fid": "buildings_1", "target_pose": [12.5, 3.0], "question_ids": ["q1"], "priority": -3},
    ]
    obs, drops = clean_observations(json.dumps(observations), grounded_fids=G, valid_leaf_ids=leaves,
                                    id_remap=remap, rid_tag="r3")
    assert obs == [
        {"target_fid": "buildings_1", "question_ids": ["r3::q1", "r3::q2"],
         "priority": 1.0, "intel_target": "the red car"},
        {"target_fid": "buildings_2", "question_ids": ["r3::q2"], "priority": 0.25, "intel_target": ""},
        {"target_fid": "buildings_1", "question_ids": ["r3::q1"], "priority": 0.0, "intel_target": ""},
    ]
    assert [(d["index"], d["reason"]) for d in drops] == [
        (2, "no_target_fid"), (3, "empty_question_ids"), (4, "non_dict_entry")]
    assert [d["entry"] for d in drops] == observations[2:5]


def test_expected_sam_classes_that_is_not_a_list_reads_as_none():
    """A leaf whose ``expected_sam_classes`` is a number or a bare string
    keeps no expected class; the forest is validated, not the episode
    crashed or the string split into letters."""
    forest = [{"id": "q1", "kind": "leaf", "text": "red?", "referent_fid": "buildings_1",
               "expected_sam_classes": 5},
              {"id": "q2", "kind": "leaf", "text": "red?", "referent_fid": "buildings_2",
               "expected_sam_classes": "car"}]
    clean, drops, _ = validate_question_tree(forest, grounded_fids=G, rid_tag="r0")
    assert drops == [] and [n["expected_sam_classes"] for n in clean] == [[], []]
