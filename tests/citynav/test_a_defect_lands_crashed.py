"""A code defect anywhere in the episode lands the row ``crashed``.

The compile, the per-stop prep, the Reasoner rounds, the finalize and the
Judge each raise their defects out of the episode, so the row is a scored
zero under ``status: crashed`` with its traceback, never an ``ok`` row with
no commit (or a ``no_plans`` abort) that reads as the method's honest
answer. Inside the compile that holds where a failure is caught per
Reasoner (Interpret, Ground and Ask, the keep-first-M test) and around tour
synthesis: only a Reasoner's own model output or the transport drops one
Reasoner, and a host fault there (a full or stale disk) re-queues the
episode as infra. Vacuity floor: each injected defect is the one the
traceback names.
"""

from __future__ import annotations

import errno
import json
import os
from types import SimpleNamespace

import pytest

import worlds.search.reasoning.compiler as compiler_mod
from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli, episode_runner
from worlds.search import SearchLoop, examination
from worlds.search.reasoning.workdir import CompileWorkdir

def _defect(*_a, **_k):
    raise KeyError("injected_defect")


@pytest.fixture
def fly(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    """One episode through the batch runner with the given stages replaced:
    a ``SearchLoop`` method by name, the stage module's entry point
    ``examination.<name>``, or the compiler's ``compile``."""

    def run(injected: dict):
        workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [
            (0.0, 60.0, [{"target_fid": "buildings_1", "question_ids": ["r0::q1"]}]),
        ])
        stub_block()
        monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
        compiler = SimpleNamespace(workdir=None)
        for name, fn in injected.items():
            if name == "compiler.compile":
                compiler.compile = fn
            elif name.startswith("examination."):
                monkeypatch.setattr(examination, name.split(".", 1)[1], fn)
            else:
                monkeypatch.setattr(SearchLoop, name, fn)
        replay_cfg.perception_resume_mask_cache = False
        return episode_runner.run_episode(
            citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, compiler,
            tmp_path, workdir=workdir,
        )

    return run


def _alive(self, **_kw):
    self.state.reasoner_alive_rids = {0}
    self.state.reasoners = {0: object()}
    self.state.last_intel_text = "the red car"


@pytest.mark.parametrize("injected", [
    {"compiler.compile": _defect},
    {"update_compile": lambda self, **kw: None, "judge_tour_end": _defect},
    {"update_compile": lambda self, **kw: None, "advance_at_stop_prep": _defect},
    {"update_compile": lambda self, **kw: None, "examination.sweep_stop": _defect},
    {"update_compile": _alive, "advance_at_stop_reasoner_for_rid": _defect},
    {"update_compile": lambda self, **kw: None, "advance_at_stop_finalize": _defect},
], ids=["compile", "judge", "prep", "sweep", "reasoner_round", "finalize"])
def test_an_injected_defect_lands_crashed(tmp_path, fly, injected):
    row, infra = fly(injected)
    assert infra is None and row is not None
    (landed,) = [json.loads(line) for line in
                 (tmp_path / _episodes.EPISODES_JSONL).read_text().splitlines() if line.strip()]
    assert landed["status"] == "crashed" and landed["commit_path"] == "crash"
    assert landed["error"] == "KeyError: 'injected_defect'"
    assert "_defect" in landed["traceback"]


def _compile_bug(*_a, **_k):
    raise TypeError("unsupported operand type(s) for +: 'NoneType' and 'str'")


def _landed(wire) -> dict:
    rows, undecodable = _rows.read_ledger(wire.out / _episodes.EPISODES_JSONL)
    assert undecodable == 0
    (row,) = rows
    return row


@pytest.mark.parametrize("site", ["run_interpret", "run_ground_and_ask", "synthesize_tour"])
def test_a_defect_inside_the_compile_lands_crashed(wire, monkeypatch, site):
    """Every Reasoner's Interpret (or Ground and Ask) raising the same bug, or
    the synthesizer raising one, once landed ``ok`` as a scored pre-flight
    abort with no traceback, done and never flown again."""
    monkeypatch.setattr(compiler_mod, site, _compile_bug)
    wire.run()
    row = _landed(wire)
    assert row["status"] == "crashed" and row["commit_path"] == "crash"
    assert row["error"].startswith("TypeError: unsupported operand")
    assert "_compile_bug" in row["traceback"]
    assert "no_tour_reason" not in row["metrics"]


@pytest.mark.parametrize("method, code", [
    ("write_tour", errno.ENOSPC),
    ("write_one_finalized", errno.ESTALE),
], ids=["tour_disk_full", "finalized_stale_handle"])
def test_a_host_fault_inside_the_compile_is_infra(wire, monkeypatch, method, code):
    def _fault(self, *_a, **_k):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(CompileWorkdir, method, _fault)
    wire.run()
    row = _landed(wire)
    assert row["status"] == "infra" and row["error"] == "OSError"
    assert cli._done_ids(wire.out) == set()


def test_the_keep_first_m_test_raises_a_defect(monkeypatch):
    """The race's validity test reads each record's tour plan; a defect in
    that read raises rather than reading as a plan that is not alive."""
    monkeypatch.setattr(compiler_mod, "plans_from_tour_plans", _compile_bug)
    with pytest.raises(TypeError):
        compiler_mod._is_alive_finalized({"reasoner_id": 0, "tour_plan_observations": []})
    assert compiler_mod._is_alive_finalized({"reasoner_id": 0, "error": "ask: bad json"}) is False
