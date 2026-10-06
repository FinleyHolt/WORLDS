"""A code defect anywhere in the episode lands the row ``crashed``.

The compile, the per-stop prep, the Reasoner rounds, the finalize and the
Judge each raise their defects out of the episode, so the row is a scored
zero under ``status: crashed`` with its traceback, never an ``ok`` row with
no commit (or a ``no_plans`` abort) that reads as the method's honest
answer. Vacuity floor: each injected defect is the one the traceback names.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run_benchmark import episode_runner
from worlds.search import SearchLoop

def _defect(*_a, **_k):
    raise KeyError("injected_defect")


@pytest.fixture
def fly(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    """One episode through the batch runner with the given SearchLoop methods replaced."""

    def run(injected: dict):
        workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [
            (0.0, 60.0, [{"target_fid": "buildings_1", "question_ids": ["r0::q1"]}]),
        ])
        stub_block()
        monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
        for name, fn in injected.items():
            monkeypatch.setattr(SearchLoop, name, fn)
        replay_cfg.perception_resume_mask_cache = False
        return episode_runner.run_episode(
            citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None),
            tmp_path, workdir=workdir,
        )

    return run


def _alive(self, **_kw):
    self.state.reasoner_alive_rids = {0}
    self.state.reasoners = {0: object()}
    self.state.last_intel_text = "the red car"


@pytest.mark.parametrize("injected", [
    {"_compile": _defect},
    {"update_compile": lambda self, **kw: None, "judge_tour_end": _defect},
    {"update_compile": lambda self, **kw: None, "advance_at_stop_prep": _defect},
    {"update_compile": lambda self, **kw: None, "_run_cross_pollination_sweep": _defect},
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
