"""``preflight_rankings`` picks each Reasoner's target binding as the Judge does.

A Reasoner whose receipt leaves its target noun empty is read at the binding
the compile's own noun names: the lowest retained Reasoner's
(``compile_turn.record_target`` keeps that receipt's noun on the state, and
the Judge falls back to it). Vacuity floor: the binding named by that noun
is not the first resolved one, so the first-resolved reading differs.
"""

from __future__ import annotations

from benchmarks.citynav.analysis.candidate_coverage import preflight_rankings
from tests.citynav.synthetic_run import write_json


def _record(workdir, rid: int, noun: str) -> None:
    write_json(workdir / "compile" / "turn_0000" / "finalized" / f"r{rid}.json", {
        "reasoner_id": rid, "error": None, "receipt": {"target_noun": noun},
        "tour_plan_observations": [{"target_fid": "buildings_1"}],
        "tour_plan_receipt": {"bindings": [
            {"name": "Holford Drive", "status": "resolved", "candidates": [{"feature_id": "roads_1"}]},
            {"name": "industrial building", "status": "resolved", "candidates": [{"feature_id": "buildings_1"}]},
        ]},
    })


def test_an_empty_noun_reads_the_binding_the_compiles_noun_names(tmp_path):
    _record(tmp_path, 0, "industrial building")
    _record(tmp_path, 1, "")
    ranked = {rid: [c["target_fid"] for c in cands] for rid, cands in preflight_rankings(tmp_path).items()}
    assert ranked == {0: ["buildings_1"], 1: ["buildings_1"]}
