"""The pre-flight-binding tier commits the target's candidate, not an anchor.

A Reasoner's receipt binds its anchors (a road, a landmark) beside its
target. The Judge reads that Reasoner's pre-flight ranking off its target
binding (``_target_binding``), but the ``preflight_binding`` fallback walked
every binding in receipt order, so a receipt that bound the road first
committed the road. The tier now walks the target binding first. Vacuity
floor: when the target binding's candidates do not ground, the tier still
answers from another binding before the leaf tier.
"""

from __future__ import annotations

from types import SimpleNamespace

from worlds.search.adjudication import _forced_preflight_choice

RECEIPT = {"bindings": [
    {"name": "Holford Drive", "status": "resolved", "candidates": [{"feature_id": "roads_1"}]},
    {"name": "industrial building", "status": "resolved",
     "candidates": [{"feature_id": "buildings_1"}, {"feature_id": "buildings_0"}]},
]}


def _choice(grounds: set[str]):
    state = SimpleNamespace(last_target_noun="industrial building", reasoner_questions={})
    return _forced_preflight_choice(
        state, {0}, {0: {"tour_plan_receipt": RECEIPT}},
        lambda fid: (1.0, 2.0) if fid in grounds else None,
    )


def test_the_target_bindings_first_grounded_candidate_is_committed():
    assert _choice({"roads_1", "buildings_1", "buildings_0"}) == ("buildings_1", "preflight_binding")
    assert _choice({"roads_1", "buildings_0"}) == ("buildings_0", "preflight_binding")


def test_an_anchor_answers_only_when_no_target_candidate_grounds():
    assert _choice({"roads_1"}) == ("roads_1", "preflight_binding")
