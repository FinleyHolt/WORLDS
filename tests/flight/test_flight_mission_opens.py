"""A flight mission opens over the real search loop and lands its row.

The ordering test drives a stub engine; this one builds what ``start``
builds, through the bench's own setup (``load_block_graph``,
``start_engine``): the block's assets, its graph, the segmenter, a real
``SearchLoop``, with only the disk and the model faked (``stub_block``), so a
signature the harness calls stale fails here instead of on the airfield.
Vacuity floor: the compile is reached once and the row lands with the
mission's id.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from benchmarks.flight import harness
from benchmarks.flight.harness import FlightHarness
from worlds.search import SearchLoop
from worlds.search.reasoning.errors import BlockAssetError, CompileInfraError


def test_start_opens_a_mission_and_end_lands_its_row(tmp_path, monkeypatch, stub_block):
    stub_block()
    compiled: list[str] = []
    monkeypatch.setattr(
        SearchLoop, "update_compile",
        lambda self, **kw: compiled.append(kw["instruction"]),
    )

    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(
        altitude_m=125.0,
        altitude_cap_m=200.0, sensor="archer_imx290_nadir",
        success_radius_m=20.0, sam={},
    )
    h.out_root = tmp_path
    h.compiler = SimpleNamespace(workdir=None)
    h.mission = None
    h.on_transcript = None

    tour = h.start(instruction="find the car", map_name="birmingham_block_1",
                   start_xy=(10.0, 20.0), episode_id="m::1#0")
    assert compiled == ["find the car"]
    assert tour.stops == [] and isinstance(h.mission.search_loop, SearchLoop)
    said = [json.loads(line)["said"] for line in (h.mission.workdir / "conversation.jsonl").read_text().splitlines()]
    assert said[-1].startswith("turn 0: no stops resolved") and said[-1].endswith("; no tour")
    row = h.end("abort")
    assert row["episode_id"] == "m::1#0" and h.mission is None
    # The launch pose is the track's first point, not a step.
    assert row["metrics"]["steps_taken"] == 0 and len(row["visited_xy"]) == 1


def _bare_harness(tmp_path) -> FlightHarness:
    h = FlightHarness.__new__(FlightHarness)
    h.cfg = SimpleNamespace(altitude_m=125.0, altitude_cap_m=200.0, sensor="archer_imx290_nadir",
                            success_radius_m=20.0, sam={})
    h.out_root = tmp_path
    h.compiler = SimpleNamespace(workdir=None)
    h.mission = None
    h.on_transcript = None
    return h


def test_a_start_that_fails_leaves_no_workdir_and_no_log_handler(tmp_path, monkeypatch, stub_block):
    """A block that cannot load mints nothing; a start that fails after the
    workdir exists takes its log handler with it, so the next mission's log
    lands only in the next mission's workdir."""
    h = _bare_harness(tmp_path)
    handlers = list(logging.getLogger().handlers)

    def missing(map_name):
        raise BlockAssetError(f"{map_name}: no bake")

    monkeypatch.setattr(harness, "load_block_graph", missing)
    with pytest.raises(BlockAssetError):
        h.start(instruction="find the car", map_name="roble_block_0", start_xy=(0.0, 0.0))
    assert list(tmp_path.iterdir()) == [] and logging.getLogger().handlers == handlers

    monkeypatch.undo()
    stub_block()

    def broken(**_kw):
        raise RuntimeError("engine")

    monkeypatch.setattr(harness, "start_engine", broken)
    with pytest.raises(RuntimeError, match="engine"):
        h.start(instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    assert h.mission is None and logging.getLogger().handlers == handlers


def test_a_start_or_resume_that_fails_closes_the_mission(tmp_path, monkeypatch, stub_block):
    """A compile that fails on the serve, or a resume refused, closes the
    mission it opened: no row lands, its log handler goes, and the next
    ``start`` opens. Vacuity floor: the failing compile was reached."""
    stub_block()
    h = _bare_harness(tmp_path)
    handlers = list(logging.getLogger().handlers)
    calls: list[str] = []

    def down(self, **kw):
        calls.append(kw["instruction"])
        raise CompileInfraError("Interpret answered 503")

    monkeypatch.setattr(SearchLoop, "update_compile", down)
    with pytest.raises(CompileInfraError):
        h.start(instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    assert calls == ["find the car"]
    assert h.mission is None and logging.getLogger().handlers == handlers

    def refused(self, src, *, instruction):
        raise ValueError("resume refused: other words")

    monkeypatch.setattr(SearchLoop, "restore_from_workdir", refused)
    with pytest.raises(ValueError, match="resume refused"):
        h.resume(tmp_path, instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    assert h.mission is None and logging.getLogger().handlers == handlers
    assert not (tmp_path / "episodes.jsonl").exists()

    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
    assert h.start(instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0),
                   target_xy=(30.0, 20.0)).stops == []
    assert h.end("abort")["metrics"]["steps_taken"] == 0


@pytest.mark.parametrize("opened_by", ["start", "resume"])
def test_a_mission_whose_compiles_left_no_stop_ends_as_the_bench_pre_flight_abort(
        opened_by, tmp_path, monkeypatch, stub_block):
    """No compile produced a tour, and a restored turn with no stop is no
    tour either, so nothing flew: as the bench's ``preflight_abort_rec``, no
    Judge runs and every success key is 0, even for a launch within the
    ring. The row counts the Reasoners the transport lost in the compile."""
    from tests.search.test_resume_from_workdir import INSTRUCTION, _plan, _write_turn

    stub_block()
    monkeypatch.setattr(SearchLoop, "update_compile",
                        lambda self, **kw: {"ensemble": {"alive_rids": [], "lost_to_transport_rids": [1, 4]}})
    judged: list[int] = []
    monkeypatch.setattr(harness, "judge_after_replay", lambda **kw: judged.append(1))
    h = _bare_harness(tmp_path / "out")
    kw = dict(instruction=INSTRUCTION, map_name="birmingham_block_1", start_xy=(10.0, 20.0),
              episode_id="m::1#0", target_xy=(15.0, 20.0))
    if opened_by == "start":
        tour = h.start(**kw)
    else:
        src = tmp_path / "src"
        _write_turn(src, 0, {0: _plan([("red SUV", "target"), ("car", "anchor")])})
        h.compiler = SimpleNamespace(workdir=None, vllm_url="u", api_key="", model="m", sensor_description="")
        tour = h.resume(src, **kw)
    assert tour.stops == []
    m = h.end("no_tour")["metrics"]
    assert judged == []
    assert (m["SR"], m["OSR"], m["spl_pos"], m["steps_taken"]) == (0, 0, 0.0, 0)
    assert (m["ended_by"], m["turns"]) == ("no_tour", 0)
    assert m["reasoners_lost_to_transport"] == (2 if opened_by == "start" else 0)


class _ScriptedCompiler:
    """Lands each compile in ``compile/turn_<step_idx>/`` as the compiler
    does, keeping a Reasoner only where ``keeps`` says, with ``stops`` stops
    (one per kept turn unless given)."""

    def __init__(self, keeps: list[bool], stops: list[int] | None = None):
        self.workdir = None
        self.keeps = list(keeps)
        self.stops = list(stops) if stops is not None else [int(k) for k in keeps]
        self.turns: list[int] = []

    def compile(self, ci, **_kw):
        self.turns.append(int(ci.step_idx))
        keep = self.keeps.pop(0)
        stops = [{"stop_id": f"stop_{i:03d}", "observations": [],
                  "pose": {"x": 1.0 + i, "y": 2.0, "alt_m": 90.0, "heading_deg": 0.0}}
                 for i in range(self.stops.pop(0))]
        turn = self.workdir / "compile" / f"turn_{ci.step_idx:04d}"
        turn.mkdir(parents=True, exist_ok=True)
        (turn / "tour.json").write_text(json.dumps({"operator_text": ci.mission["instruction"], "stops": stops}))
        return {"ensemble": {"alive_rids": [0] if keep else []},
                "reasoners": [{"reasoner_id": 0, "_persistent_reasoner": object()}]}


def test_each_compile_lands_its_own_turn(tmp_path, stub_block):
    """A compile that keeps no Reasoner keeps its turn: the next compile
    lands the next one, and a tour compiled after it is that turn's. The
    transcript says there is no tour until one is compiled. Vacuity floor:
    three compiles ran."""
    stub_block()
    h = _bare_harness(tmp_path)
    h.compiler = _ScriptedCompiler([False, False, True])
    h.start(instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    assert h.tasking("the car is red").stops == []
    said = [json.loads(line)["said"] for line in (h.mission.workdir / "conversation.jsonl").read_text().splitlines()]
    assert said[-1].endswith("; no tour")
    tour = h.tasking("the car is a red SUV")
    assert h.compiler.turns == [0, 1, 2]
    texts = [json.loads((h.mission.workdir / "compile" / f"turn_{t:04d}" / "tour.json").read_text())["operator_text"]
             for t in (0, 1, 2)]
    assert texts == ["find the car", "the car is red", "the car is a red SUV"]
    assert (tour.turn, [s.stop_id for s in tour.stops]) == (2, ["stop_000"])
    assert h.mission.search_loop.state.compile_seq == 3
    h.end("abort")


def test_a_compile_after_a_resume_lands_the_turn_after_the_restored_one(tmp_path, stub_block):
    from tests.search.test_resume_from_workdir import INSTRUCTION, _plan, _write_turn

    stub_block()
    src = tmp_path / "src"
    _write_turn(src, 3, {0: _plan([("red SUV", "target")])})
    h = _bare_harness(tmp_path / "out")
    h.compiler = _ScriptedCompiler([True])
    h.compiler.vllm_url, h.compiler.api_key, h.compiler.model, h.compiler.sensor_description = "u", "", "m", ""
    h.resume(src, instruction=INSTRUCTION, map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    assert h.tasking("the SUV is by the gym").turn == 4 and h.compiler.turns == [4]
    h.end("abort")


def test_a_revision_that_keeps_a_reasoner_but_resolves_no_stop_is_flown_under_its_words(tmp_path, stub_block):
    """The engine re-arms the Reasoners with such a revision, so the harness
    adopts it too: stop packets and the Judge carry its words, re-sending it
    is no new tasking, and the tour flown is still the turn its stops were
    read from. A revision that keeps no Reasoner changes nothing."""
    stub_block()
    h = _bare_harness(tmp_path)
    h.compiler = _ScriptedCompiler([True, True, False], stops=[2, 0, 0])
    h.start(instruction="find the car", map_name="birmingham_block_1", start_xy=(10.0, 20.0))
    tour = h.tasking("actually the red SUV")
    assert (tour.turn, [s.stop_id for s in tour.stops]) == (0, ["stop_000", "stop_001"])
    assert h.mission.instruction == "actually the red SUV"
    assert h.tasking("actually the red SUV") is None
    tour = h.tasking("the SUV is blue")
    assert (tour.turn, len(tour.stops)) == (0, 2)
    assert h.mission.instruction == "actually the red SUV"
    assert h.compiler.turns == [0, 1, 2]
    h.end("abort")
