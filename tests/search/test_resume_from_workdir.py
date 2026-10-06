"""Resuming a compile off disk, so the field pays for the flight and not the compile.

The compile is the slow half of a mission and the field has the least time
and the worst link to spend on it. Every compile turn already writes
``compile/turn_<NNNN>/finalized/r*.json`` beside ``tour.json``;
``SearchLoop.restore_from_workdir`` reads those records back, rebuilds the
concept union as a fresh compile does (``extract_reasoner_concepts``,
placeholders dropped), re-arms exactly the Reasoners a fresh compile keeps (a
plan that reaches a grounded question, ``compiler._is_alive_finalized``;
never a culled, dropped or broken one) and marks the instruction compiled.
The records here are written by the engine's own writers
(``compiler._finalize_reasoner`` through ``CompileWorkdir``), so a schema the
writer changes and the reader does not follow fails here.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.reasoning.compiler import _finalize_reasoner
from worlds.search.reasoning.workdir import CompileWorkdir
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import ObjectGraph

INSTRUCTION = "Find my red SUV."


def _plan(concepts: list[tuple[str, str]], noun: str = "red SUV") -> dict:
    return {"target_noun": noun, "target_habitat": "", "rough_plan": "look in the lot",
            "anchors": [], "discriminators": [],
            "sam_concepts": [{"class": c, "role": r} for c, r in concepts]}


def _write_turn(workdir: Path, turn: int, plans: dict[int, dict], *, words: str = INSTRUCTION) -> None:
    """One compile turn as the compiler lands it: a finalized record per
    Reasoner, and the tour the turn was made for."""
    out = CompileWorkdir(workdir, turn)
    for rid, plan in plans.items():
        rec = _finalize_reasoner(rid, plan, [], t_start=time.monotonic(), parse_ms=1.0, seed=7 + rid)
        rec["tour_plan_observations"] = [{"target_fid": "parking_0", "question_ids": [f"r{rid}::q1"]}]
        rec["questions"] = [{"id": f"r{rid}::q1", "kind": "leaf", "referent_fid": "parking_0"}]
        out.write_one_finalized(rec)
    out.write_tour([], header={"turn": turn, "operator_text": words})


@pytest.fixture
def loop():
    """A started loop whose segmenter's concept setter records what it is handed."""
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=10, width=10, cell_size_m=2.0),
                       object_graph=graph)
    pushed: list[list[str]] = []
    loop = SearchLoop(SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
                      base_features={}, sam_concept_setter=pushed.append,
                      compiler=SimpleNamespace(vllm_url="u", api_key="", model="m"))
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.pushed = pushed
    return loop


def test_a_restored_compile_rearms_the_reasoners_and_the_segmenter(tmp_path, loop):
    _write_turn(tmp_path, 0, {
        0: _plan([("red SUV", "target"), ("car", "anchor")]),
        1: _plan([("red SUV", "target"), ("parking lot", "anchor")]),
    })
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)

    assert summary["turn"] == 0 and summary["reasoners_armed"] == [0, 1]
    union = {c.lower() for c in summary["sam_concepts"]}
    assert "red suv" in union and len(union) >= 3
    # The segmenter is handed the union, and the words count as compiled.
    assert loop.pushed == [summary["sam_concepts"]]
    assert loop.should_compile(INSTRUCTION) is False
    s = loop.state
    assert s.reasoner_alive_rids == {0, 1} and s.compile_seq == 1
    assert s.reasoner_questions[1] == [{"id": "r1::q1", "kind": "leaf", "referent_fid": "parking_0"}]
    # Each re-armed Reasoner is seeded with the instruction; none is cue-blind.
    for rid in (0, 1):
        assert INSTRUCTION in s.reasoners[rid].messages[-1]["content"]
        assert s.reasoners[rid].seed == 7 + rid
    # A resumed flight starts before its commit, never after.
    assert s.confirmed_target_xy is None and s.locked_detection_id is None


def test_the_latest_turn_naming_a_concept_is_the_one_restored(tmp_path, loop):
    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target")])})
    _write_turn(tmp_path, 1, {0: _plan([("", "target"), ("   ", "anchor")]), 1: _plan([])})
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert summary["turn"] == 0 and summary["reasoners_armed"] == [0]


def test_a_workdir_no_record_of_which_names_a_concept_is_refused(tmp_path, loop):
    _write_turn(tmp_path, 0, {0: _plan([("", "target")])})
    with pytest.raises(FileNotFoundError, match="restorable sam_concepts"):
        loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)


def test_the_method_refuses_before_start() -> None:
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=10, width=10, cell_size_m=2.0),
                       object_graph=graph)
    unstarted = SearchLoop(SearchLoopConfig(), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
                           base_features={}, compiler=SimpleNamespace(vllm_url="u", api_key="", model="m"))
    with pytest.raises(RuntimeError, match="start must be called"):
        unstarted.restore_from_workdir("/nonexistent", instruction="x")


def test_a_compile_made_for_other_words_is_refused(tmp_path: Path, loop) -> None:
    """The quiet failure this guard exists for.

    A resumed compile keyed to superseded words would rebuild the OLD
    intent's union, spec and reasoners, then mark the NEW words as already
    compiled — so nothing recompiles and the mission flies the old plan
    under the new instruction, looking like it worked. A wording changed
    between preflight and flight is precisely when a resume gets reached
    for, so the mismatch has to be loud.
    """
    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target")])})
    with pytest.raises(ValueError, match="different instruction"):
        loop.restore_from_workdir(tmp_path, instruction="Fly to the pool.")
    assert loop.pushed == [] and loop.should_compile("Fly to the pool.") is True


def test_a_resumed_flight_reads_the_receipt_as_a_fresh_compile_does(tmp_path, loop, monkeypatch):
    """The Judge's REASONERS' READING is the receipt's target noun and
    habitat. A fresh compile records both from the best Reasoner's receipt
    (``compile_turn.arm_reasoners``); a resume recorded a lower-cased noun
    and no habitat, so a resumed mission's Judge read less of the
    instruction than a fresh one."""
    from worlds.search.reasoning import judge

    habitat = "on the top deck of the parking garage"
    plans = {1: _plan([("red SUV", "target")]), 0: _plan([("red SUV", "target")])}
    plans[0]["target_habitat"] = habitat
    _write_turn(tmp_path, 0, plans)
    loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert (loop.state.last_target_noun, loop.state.last_target_habitat) == ("red SUV", habitat)

    seen: dict = {}

    def _judge(*, blocks, **kw):
        seen["message"] = judge.build_judge_user_message(
            blocks, allow_extension=kw["allow_extension"],
            extensions_so_far=kw["extensions_so_far"], max_extensions=kw["max_extensions"])
        return {"terminal": "submit_final_target", "target_fid": "parking_0", "rationale": "r"}

    monkeypatch.setattr(judge, "run_judge", _judge)
    loop.state.cross_pollinate_records = [{"candidate_fid": "parking_0", "question_id": "r0::q1"}]
    loop.judge_tour_end(operator_intel=INSTRUCTION, workdir=None)
    assert f"red SUV; {habitat}" in seen["message"]


LEAF = {"id": "q1", "kind": "leaf", "text": "is it red?", "referent_fid": "parking_0"}


def _record(rid: int, concepts, **over) -> dict:
    rec = _finalize_reasoner(rid, _plan(concepts), [], t_start=time.monotonic(), parse_ms=1.0, seed=rid)
    rec["tour_plan_observations"] = [{"target_fid": "parking_0", "question_ids": [f"r{rid}::q1"]}]
    rec["questions"] = [dict(LEAF, id=f"r{rid}::q1")]
    rec.update(over)
    return rec


def test_a_resume_rearms_only_the_reasoners_a_compile_keeps(tmp_path: Path, loop):
    out = CompileWorkdir(tmp_path, 0)
    concepts = [("red SUV", "target")]
    for rec in (
        _record(0, concepts),
        _record(1, concepts, tour_plan_observations=[]),  # the broken filter's reject
        _record(2, concepts, dropped=True, dropped_reason="first_m", error="dropped: first_m",
                tour_plan_observations=None),  # the race's cull
    ):
        out.write_one_finalized(rec)
    out.write_tour([], header={"turn": 0, "operator_text": INSTRUCTION})
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert summary["reasoners_armed"] == [0] and loop.state.reasoner_alive_rids == {0}


@pytest.mark.parametrize("placeholder", ["none", "N/A", "null"])
def test_a_resumed_union_drops_the_placeholders_a_fresh_one_drops(tmp_path: Path, loop, placeholder):
    out = CompileWorkdir(tmp_path, 0)
    out.write_one_finalized(_record(0, [("red SUV", "target"), (placeholder, "anchor")]))
    out.write_tour([], header={"turn": 0, "operator_text": INSTRUCTION})
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert summary["sam_concepts"] == ["red suv"]
