"""Every row's ``metrics.wall_s`` is its episode's worker seconds, setup to row, for every arm.

Table III's worker hours sum it. It once meant the post-setup time for
WORLDS, the time from the start for a crash, and the policy call alone for a
baseline, so the arms' sums counted different things.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from benchmarks.citynav.run import episode as rc
from benchmarks.citynav.run import episode_setup
from worlds.search import SearchLoop

SETUP_S = 0.2


def _slow_setup(monkeypatch, stub_block):
    assets = stub_block()

    def load(map_name):
        time.sleep(SETUP_S)
        return assets

    monkeypatch.setattr(episode_setup, "load_block_assets", load)


def test_a_worlds_row_counts_its_setup(tmp_path, monkeypatch, stub_block, replay_cfg, citynav_row):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    _slow_setup(monkeypatch, stub_block)
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)  # no plan: an abort
    rec = rc._run_episode(citynav_row(), SimpleNamespace(workdir=tmp_path), replay_cfg, row_index=0)
    assert rec["metrics"]["wall_s"] >= SETUP_S


def test_a_baseline_row_counts_its_setup(tmp_path, monkeypatch, stub_block, replay_cfg, citynav_row):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    _slow_setup(monkeypatch, stub_block)
    replay_cfg.policy = "visa"
    monkeypatch.setattr(rc, "policy_entry", lambda policy: lambda **kw: {
        "episode_id": kw["episode"].episode_id, "metrics": {"SR": 0, "steps_taken": 0}})
    rec = rc._run_episode(citynav_row(), None, replay_cfg, row_index=0)
    assert rec["metrics"]["wall_s"] >= SETUP_S
