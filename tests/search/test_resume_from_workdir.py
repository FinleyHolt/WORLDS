"""Resuming a compile off disk, so the field pays for the flight and not the compile.

The compile is the slow half of a mission and the field has the least time
and the worst link to spend on it. Every compile turn already writes
``compile/turn_<NNNN>/finalized/r*.json`` beside ``tour.json``;
``SearchLoop.restore_from_workdir`` reads those records back, restores the
concept union the turn's ``tour.json`` records, re-arms exactly the
Reasoners a fresh compile keeps (a plan that reaches a grounded question,
``compiler._is_alive_finalized``;
never a culled, dropped or broken one) and marks the instruction compiled.
The records here are written by the engine's own writers
(``compiler._finalize_reasoner`` through ``CompileWorkdir``), so a schema the
writer changes and the reader does not follow fails here.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.feature_tour import FeatureTour
from worlds.search.reasoning.compiler import _finalize_reasoner
from worlds.search.reasoning.concept_union import concept_union
from worlds.search.reasoning.workdir import CompileWorkdir
from worlds.perception.geolocate import TileFrame
from worlds.sws.graph.model import ObjectGraph

INSTRUCTION = "Find my red SUV."


def _plan(concepts: list[tuple[str, str]], noun: str = "red SUV") -> dict:
    return {"target_noun": noun, "target_habitat": "", "rough_plan": "look in the lot",
            "anchors": [], "discriminators": [],
            "sam_concepts": [{"class": c, "role": r} for c, r in concepts]}


def _write_turn(workdir: Path, turn: int, plans: dict[int, dict], *, words: str = INSTRUCTION,
                union: list[str] | None = None) -> None:
    """One compile turn as the compiler lands it: a finalized record per
    Reasoner, and the tour the turn was made for, with the concept union it
    compiled with (``union``; by default the one a fresh compile builds from
    these Reasoners)."""
    out = CompileWorkdir(workdir, turn)
    records = []
    for rid, plan in plans.items():
        rec = _finalize_reasoner(rid, plan, seed=7 + rid)
        rec["interpret_plan"] = dict(plan)
        rec["tour_plan_observations"] = [{"target_fid": "parking_0", "question_ids": [f"r{rid}::q1"]}]
        rec["questions"] = [{"id": f"r{rid}::q1", "kind": "leaf", "referent_fid": "parking_0"}]
        out.write_one_finalized(rec)
        records.append(rec)
    if union is None:
        union = concept_union([rec["parse_tree"] for rec in records])
    out.write_tour([], header={"turn": turn, "operator_text": words, "sam_concepts_union": union})


@pytest.fixture
def loop():
    """A started loop whose segmenter's concept setter records what it is handed."""
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    pushed: list[list[str]] = []
    loop = SearchLoop(SearchLoopConfig(), TileFrame(0.0, 0.0, 2.0, (10, 10)), ortho_ground_z_m=0.0, tile_name="t",
                      base_features={}, sam_concept_setter=pushed.append,
                      compiler=SimpleNamespace(vllm_url="u", api_key="", model="m", sensor_description=""))
    loop.start(graph=graph)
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
    assert s.sam_concepts == summary["sam_concepts"]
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
    unstarted = SearchLoop(SearchLoopConfig(), TileFrame(0.0, 0.0, 2.0, (10, 10)), ortho_ground_z_m=0.0, tile_name="t",
                           base_features={}, compiler=SimpleNamespace(vllm_url="u", api_key="", model="m", sensor_description=""))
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
    """The Judge's REASONERS' READING is each alive Reasoner's receipt's
    target noun and habitat, and the pre-flight candidates key on the best
    Reasoner's noun (``compile_turn.arm_reasoners``). A resume reads both
    off the receipts a fresh compile writes, so a resumed mission's Judge
    reads as much of the instruction as a fresh one."""
    from worlds.search.reasoning import judge

    habitat = "on the top deck of the parking garage"
    plans = {1: _plan([("red SUV", "target")]), 0: _plan([("red SUV", "target")])}
    plans[0]["target_habitat"] = habitat
    _write_turn(tmp_path, 0, plans)
    loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert loop.state.last_target_noun == "red SUV"

    seen: dict = {}

    def _judge(*, blocks, **kw):
        seen["message"] = judge.build_judge_user_message(
            blocks, allow_extension=kw["allow_extension"],
            extensions_so_far=kw["extensions_so_far"], max_extensions=kw["max_extensions"])
        return {"terminal": "submit_final_target", "target_fid": "parking_0", "rationale": "r"}

    monkeypatch.setattr(judge, "run_judge", _judge)
    loop.state.cross_pollinate_records = [{"candidate_fid": "parking_0", "question_id": "r0::q1"}]
    loop.judge_tour_end(operator_intel=INSTRUCTION, workdir=tmp_path)
    assert f"  r0: red SUV; {habitat}\n  r1: red SUV\n" in seen["message"]


LEAF = {"id": "q1", "kind": "leaf", "text": "is it red?", "referent_fid": "parking_0"}


def _record(rid: int, concepts, **over) -> dict:
    rec = _finalize_reasoner(rid, _plan(concepts), seed=rid)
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
    out.write_tour([], header={"turn": 0, "operator_text": INSTRUCTION, "sam_concepts_union": ["red suv"]})
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert summary["reasoners_armed"] == [0] and loop.state.reasoner_alive_rids == {0}


@pytest.mark.parametrize("placeholder", ["none", "N/A", "null"])
def test_the_concept_union_drops_placeholder_concepts(placeholder):
    assert concept_union([_plan([("red SUV", "target"), (placeholder, "anchor")])]) == ["red suv"]


def test_a_resumed_flight_flies_the_restored_turns_tour(tmp_path: Path):
    """The tour is the restored turn's own: a turn whose records name
    concepts but whose tour has no stop is never paired with an older
    turn's stops."""
    for turn, stops in ((0, [{"stop_id": "stop_000", "observations": [],
                              "pose": {"x": 1.0, "y": 2.0, "alt_m": 90.0, "heading_deg": 0.0}}]),
                        (1, [])):
        tdir = tmp_path / "compile" / f"turn_{turn:04d}"
        tdir.mkdir(parents=True)
        (tdir / "tour.json").write_text(json.dumps({"stops": stops}))
    assert [vp.fid for vp in FeatureTour.from_tour_json(tmp_path, turn=0).viewpoints] == ["stop_000"]
    assert FeatureTour.from_tour_json(tmp_path, turn=1).viewpoints == []


def test_a_resumed_flight_harness_flies_the_restored_turns_tour(tmp_path: Path, loop, monkeypatch):
    """At the seam: ``FlightHarness.resume`` restores the latest turn that kept
    a Reasoner, here turn 1 with no stop, and flies that turn's tour, never
    turn 0's stop."""
    from benchmarks.flight.harness import FlightHarness

    src = tmp_path / "preflight"
    _write_turn(src, 0, {0: _plan([("red SUV", "target")])})
    (src / "compile" / "turn_0000" / "tour.json").write_text(json.dumps({"stops": [
        {"stop_id": "stop_000", "observations": [],
         "pose": {"x": 1.0, "y": 2.0, "alt_m": 90.0, "heading_deg": 0.0}}]}))
    _write_turn(src, 1, {0: _plan([("red SUV", "target")])})

    h = FlightHarness.__new__(FlightHarness)
    h.mission, h.on_transcript = None, None
    h.cfg = SimpleNamespace(altitude_cap_m=120.0)
    workdir = tmp_path / "mission"
    workdir.mkdir()

    def open_mission(**_kw):
        h.mission = SimpleNamespace(search_loop=loop, feature_tour=None, workdir=workdir, frame_counter=0,
                                    state=SimpleNamespace(pose_xy=(0.0, 0.0)), cruise_z=90.0, ground_z=0.0)

    monkeypatch.setattr(h, "_open_mission", open_mission)
    tour = h.resume(src, instruction=INSTRUCTION)
    assert [s.stop_id for s in tour.stops] == []


def test_a_turn_that_kept_no_reasoner_is_never_the_one_restored(tmp_path: Path, loop):
    """A turn whose every Reasoner was lost at Ground and Ask still names
    concepts, but a fresh compile kept nothing from it and did not mark the
    words compiled; resume restores the last turn that kept a Reasoner."""
    from worlds.search.reasoning import compiler as C

    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target")])})
    out = CompileWorkdir(tmp_path, 1)
    for rid in (0, 1):
        row = C._interpret_row(rid, rid, _plan([("truck", "target")]), error=None)
        out.write_one_finalized(C._unfinished_record(row, rid=rid, error="ground_and_ask: ReadTimeout"))
    summary = loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    assert summary["turn"] == 0 and summary["reasoners_armed"] == [0]
    assert summary["sam_concepts"] == ["red suv"]


def test_a_revised_mission_resumes_the_turn_compiled_for_the_asked_words(tmp_path: Path, loop) -> None:
    """A mission's identity is its original instruction: a workdir whose
    later turn was a revision resumes, under the original words, the
    latest turn compiled for them; the revision then lands as a tasking
    again. Words no turn was compiled for are refused, naming the latest
    turn's."""
    revised = "Find my red SUV. It is on the roof now."
    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target")])})
    _write_turn(tmp_path, 1, {0: _plan([("red SUV", "target"), ("roof", "anchor")])}, words=revised)
    assert loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)["turn"] == 0
    assert loop.should_compile(revised) is True
    with pytest.raises(ValueError, match="roof now"):
        loop.restore_from_workdir(tmp_path, instruction="Fly to the pool.")


def test_a_resumed_follow_on_turn_restores_the_union_the_mission_flew(tmp_path: Path, loop) -> None:
    """A follow-on turn's records are only the Reasoners it continued, while
    the mission flew the first compile's whole union; resume restores that
    union, culled Reasoners' concepts included."""
    revised = "Find my red SUV. It is by the garage."
    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target"), ("car", "anchor")]),
                              1: _plan([("red SUV", "target"), ("parking lot", "anchor")])})
    flown = json.loads((tmp_path / "compile" / "turn_0000" / "tour.json").read_text())["sam_concepts_union"]
    assert "parking lot" in flown
    _write_turn(tmp_path, 1, {0: _plan([("red SUV", "target"), ("car", "anchor")])}, words=revised, union=flown)
    summary = loop.restore_from_workdir(tmp_path, instruction=revised)
    assert summary["turn"] == 1 and summary["sam_concepts"] == flown and loop.pushed == [flown]


def test_the_revision_itself_resumes_its_own_turn(tmp_path: Path, loop) -> None:
    revised = "Find my red SUV. It is on the roof now."
    _write_turn(tmp_path, 0, {0: _plan([("red SUV", "target")])})
    _write_turn(tmp_path, 1, {0: _plan([("red SUV", "target"), ("roof", "anchor")])}, words=revised)
    assert loop.restore_from_workdir(tmp_path, instruction=revised)["turn"] == 1


def test_a_revision_after_a_resume_reuses_each_reasoners_interpret_plan(tmp_path: Path, loop, monkeypatch) -> None:
    """The record ``run_ground_and_ask`` lands carries the Reasoner's
    Interpret plan through the workdir, so the delta compile after a resume
    serves Ask the same "Names to cover" as one after a fresh compile."""
    from worlds.search import compile_turn
    from worlds.search.reasoning import compiler
    from worlds.search.reasoning.ask import expected_anchor_names

    plan = _plan([("red SUV", "target"), ("parking garage", "anchor")])
    plan["anchors"] = [{"name_or_concept": "Via Ortega Garage"}]
    monkeypatch.setattr(compiler, "run_ground", lambda *a, **k: None)
    monkeypatch.setattr(compiler, "run_ask", lambda *a, **k: SimpleNamespace(
        receipt={"target_noun": "red SUV"},
        observations=[{"target_fid": "parking_0", "question_ids": ["r0::q1"]}],
        questions=[{"id": "r0::q1", "kind": "leaf", "referent_fid": "parking_0"}]))
    rec, _ = compiler.run_ground_and_ask(SimpleNamespace(reasoner=SimpleNamespace(), plan=plan), ctx=None,
                                         reasoner_id=0, examiner_enabled=True)
    out = CompileWorkdir(tmp_path, 0)
    out.write_one_finalized(rec)
    out.write_tour([], header={"turn": 0, "operator_text": INSTRUCTION, "sam_concepts_union": concept_union([plan])})
    loop.restore_from_workdir(tmp_path, instruction=INSTRUCTION)
    _, plans = compile_turn.delta_reuse(loop.state)
    assert expected_anchor_names(plans.get(0) or {}) == expected_anchor_names(plan) != []
