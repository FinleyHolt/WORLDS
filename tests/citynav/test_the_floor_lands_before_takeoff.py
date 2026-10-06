"""The pre-flight floor is on disk, as ``flying``, before the sweep starts.

An attempt killed mid-flight leaves its pre-flight plan in ``episode.json``
under ``status: flying`` (never scored), and the landed row replaces it.
Vacuity floor: the floor is read from disk at the moment the sweep starts,
and the landed row is the scored one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.run import episode_runner
from benchmarks.citynav.run import episode as rc
from benchmarks.citynav.run.pass_sweep import STOP_PHASES
from worlds.search import SearchLoop

def test_the_floor_is_flying_when_the_sweep_starts(
    tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row,
):
    workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [(0.0, 60.0)])
    stub_block(crop=False)
    monkeypatch.setattr(SearchLoop, "update_compile", lambda self, **kw: None)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    seen: dict = {}

    def _sweep(**_kw):
        seen["floor"] = json.loads((workdir / _episodes.EPISODE_JSON).read_text())
        return dict.fromkeys(STOP_PHASES, 0.0), 0

    monkeypatch.setattr(rc, "run_pass_sweep", _sweep)
    replay_cfg.perception_resume_mask_cache = False
    row, infra = episode_runner.run_episode(
        citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None),
        tmp_path, workdir=workdir,
    )
    floor = seen["floor"]
    assert floor["status"] == _episodes.STATUS_FLYING and floor["provisional"] is True
    assert floor["workdir"] == str(workdir) and floor["pred_xy"] == [0.0, 60.0]
    assert infra is None and row["status"] == "ok"
    assert json.loads((workdir / _episodes.EPISODE_JSON).read_text())["status"] == "ok"
