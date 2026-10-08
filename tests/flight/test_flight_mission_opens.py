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
    ring."""
    from tests.search.test_resume_from_workdir import INSTRUCTION, _plan, _write_turn

    stub_block()
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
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
