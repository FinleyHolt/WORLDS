"""The stop packet renders a composition node with its rule and child weights.

A Reasoner's question forest reaches its stop packet depth-first: a
composition names its rule (and its weights, when it has them) and carries,
under each candidate, the sweep records of every leaf beneath it; a leaf
carries its own. The text is served, so it is pinned whole.
"""

from __future__ import annotations

from worlds.search.reasoning.packets import _render_question_tree_block
from worlds.search.reasoning.question_tree import validate_question_tree

FOREST = [
    {"id": "c1", "kind": "composition", "text": "a red car by the lot",
     "composition_rule": "weighted_and", "children_weights": {"q1": 0.7, "q2": 0.3}},
    {"id": "q1", "parent_id": "c1", "kind": "leaf", "text": "is it red?", "referent_fid": "b1",
     "attribute_axis": "colour", "expected_sam_classes": ["car"]},
    {"id": "q2", "parent_id": "c1", "kind": "leaf", "text": "beside a lot?", "referent_fid": "b1"},
    {"id": "c2", "kind": "composition", "text": "either", "composition_rule": "or"},
    {"id": "q3", "parent_id": "c2", "kind": "leaf", "text": "a truck?", "referent_fid": "b1"},
]
SWEEP = {"b1": [{"question_id": "r0::q1", "question_text": "is it red?", "referent_fid": "b1",
                 "attribute_axis": "colour", "match_score": 0.9, "visibility": 0.8,
                 "evidence_summary": "red paint"}]}

RENDERED = """\
  - r0::c1 composition rule=WEIGHTED_AND weights={'r0::q1': 0.7, 'r0::q2': 0.3} 'a red car by the lot'
      candidate b1:
        sweep qid=r0::q1 'is it red?' ref=b1 axis=colour match=0.90 vis=0.80 :: red paint
    - r0::q1 leaf ref=b1 axis=colour expected_sam_classes=['car'] 'is it red?'
        candidate b1:
          sweep qid=r0::q1 'is it red?' ref=b1 axis=colour match=0.90 vis=0.80 :: red paint
    - r0::q2 leaf ref=b1 axis=other expected_sam_classes=[] 'beside a lot?'
        candidate b1:
          (no sweep record for this candidate yet)
  - r0::c2 composition rule=OR 'either'
      candidate b1:
        (no sweep record for this candidate yet)
    - r0::q3 leaf ref=b1 axis=other expected_sam_classes=[] 'a truck?'
        candidate b1:
          (no sweep record for this candidate yet)"""


def test_a_composition_renders_its_rule_its_weights_and_its_leaves_records():
    questions, drops, _ = validate_question_tree(FOREST, grounded_fids={"b1"}, rid_tag="r0")
    assert drops == []
    assert _render_question_tree_block(questions=questions, candidate_fids=["b1"],
                                       sweep_by_fid=SWEEP) == RENDERED
