"""Resuming a compile off disk, so the field pays for the flight and not the compile.

The compile is the slow half of a mission and the field has the least time
and the worst link to spend on it. Every compile turn already writes
``compile/turn_<NNNN>/finalized/r*.json``; these pin that those records are
enough to rebuild the concept union without a reasoner, which is what
``SearchLoop.restore_from_workdir`` promises.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worlds.search.reasoning.concept_union import ConceptUnionBuilder


def _write_turn(root: Path, turn: int, per_reasoner: dict[str, list[dict]]) -> None:
    fdir = root / "compile" / f"turn_{turn:04d}" / "finalized"
    fdir.mkdir(parents=True, exist_ok=True)
    for rid, concepts in per_reasoner.items():
        (fdir / f"r{rid}.json").write_text(json.dumps({
            "reasoner_id": rid,
            "parse_tree": {"sam_concepts": concepts},
        }))


def _restorable(rec: dict) -> list[tuple[str, str]]:
    """The extraction restore_from_workdir performs on one finalized record."""
    tree = rec.get("parse_tree")
    raw = (tree or {}).get("sam_concepts") if isinstance(tree, dict) else None
    return [(str(c["class"]).strip(), str(c.get("role") or "target"))
            for c in (raw or []) if isinstance(c, dict) and str(c.get("class") or "").strip()]


def test_a_finalized_record_carries_enough_to_rebuild_the_union(tmp_path: Path) -> None:
    _write_turn(tmp_path, 0, {
        "0": [{"class": "red SUV", "role": "target"}, {"class": "car", "role": "anchor"}],
        "1": [{"class": "red SUV", "role": "target"}, {"class": "parking lot", "role": "anchor"}],
    })
    props = {}
    for hp in sorted((tmp_path / "compile" / "turn_0000" / "finalized").glob("r*.json")):
        rec = json.loads(hp.read_text())
        props[str(rec["reasoner_id"])] = _restorable(rec)
    union = ConceptUnionBuilder().build(props).union
    # The union is what SAM is handed; a resume that lost it would fly blind.
    assert "red suv" in {c.lower() for c in union}
    assert len(union) >= 3


def test_a_record_naming_no_concept_is_not_restorable(tmp_path: Path) -> None:
    # A turn whose records name nothing must be SKIPPED, not selected and then
    # failed on: the restorability gate and the union consumer agree.
    _write_turn(tmp_path, 0, {"0": [{"class": ""}, {"class": "   "}]})
    rec = json.loads((tmp_path / "compile" / "turn_0000" / "finalized" / "r0.json").read_text())
    assert _restorable(rec) == []


def test_the_method_exists_and_refuses_before_start() -> None:
    from worlds.search.search_loop import SearchLoop

    assert hasattr(SearchLoop, "restore_from_workdir")
    loop = SearchLoop.__new__(SearchLoop)
    loop._state = None
    with pytest.raises(RuntimeError, match="start must be called"):
        loop.restore_from_workdir("/nonexistent", instruction="x")


def test_a_real_flight_workdir_restores_when_one_is_present() -> None:
    """VACUITY FLOOR: when a real run is on disk, its concepts must rebuild.

    The synthetic cases above would pass against a schema that drifted away
    from what the engine actually writes; this one cannot.
    """
    runs = sorted(Path("output/flight").glob("*/citynav_*/compile"))
    if not runs:
        pytest.skip("no flight workdir on disk to read")
    root = runs[-1].parent
    found = {}
    for fdir in sorted((root / "compile").glob("turn_*/finalized")):
        props = {}
        for hp in sorted(fdir.glob("r*.json")):
            rec = json.loads(hp.read_text())
            c = _restorable(rec)
            if rec.get("reasoner_id") is not None and c:
                props[str(rec["reasoner_id"])] = c
        if props:
            found[fdir.parent.name] = ConceptUnionBuilder().build(props).union
    assert found, f"{root} carries no turn with restorable sam_concepts"
    assert all(u for u in found.values()), found


def test_a_compile_made_for_other_words_is_refused(tmp_path: Path) -> None:
    """The quiet failure this guard exists for.

    A resumed compile keyed to superseded words would rebuild the OLD
    intent's union, spec and reasoners, then mark the NEW words as already
    compiled — so nothing recompiles and the mission flies the old plan
    under the new instruction, looking like it worked. A wording changed
    between preflight and flight is precisely when a resume gets reached
    for, so the mismatch has to be loud.
    """
    from worlds.search.search_loop import SearchLoop

    turn = tmp_path / "compile" / "turn_0000"
    (turn / "finalized").mkdir(parents=True)
    (turn / "finalized" / "r0.json").write_text(json.dumps({
        "reasoner_id": 0,
        "parse_tree": {"sam_concepts": [{"class": "red SUV", "role": "target"}]},
    }))
    (turn / "tour.json").write_text(json.dumps({"operator_text": "Find my red SUV."}))

    loop = SearchLoop.__new__(SearchLoop)
    loop._state = object()          # past the start() guard; the check fires first
    with pytest.raises(ValueError, match="different instruction"):
        loop.restore_from_workdir(tmp_path, instruction="Fly to the pool.")
