"""An episode starts at the altitude upstream CityNav starts it at.

Upstream's start pose is the split row's whole ``trajectory[0]``
(``gsamllavanav/dataset/mturk_trajectory.py``: ``start_pose =
trajectory[0].xyzyaw``), z included, and every sensing stop flies at the
start altitude, so it sets each frame's footprint. The row's z is held to the
flight envelope: at least a metre above the block's ground, at most the
config's ceiling. The baselines take the same altitude through the seam.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from benchmarks.citynav.run import episode_runner
from worlds.perception.ortho.ground_level import GROUND_LEVEL
from worlds.search import SearchLoop

GROUND = GROUND_LEVEL["birmingham_block_1"]


@pytest.fixture
def flown_start(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    """The altitude the headline arm's replay of a one-stop tour starts at,
    for a row whose start pose is at ``z``; the compile is told it too."""

    def run(z: float) -> tuple[float, float]:
        workdir = write_tour(tmp_path / f"citynav_20260101_000000_z{z:g}", [(0.0, 60.0)])
        stub_block()
        compiled = {}
        monkeypatch.setattr(SearchLoop, "update_compile",
                            lambda self, **kw: compiled.update(kw))
        monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
        replay_cfg.perception_resume_mask_cache = False
        row = citynav_row()
        row["trajectory"][0][2] = z
        landed, infra = episode_runner.run_episode(
            row, replay_cfg, {"birmingham_block_1": [{}]},
            SimpleNamespace(workdir=None), tmp_path, workdir=workdir,
        )
        assert infra is None and landed["status"] == "ok"
        flown = json.loads((workdir / "run" / "compliant_trajectory.json").read_text())
        return flown["start_alt_m"], compiled["altitude_m"]

    return run


def test_an_episode_starts_at_its_rows_z(flown_start):
    assert flown_start(137.25) == (137.25, 137.25)
    assert flown_start(104.0) == (104.0, 104.0)


def test_a_row_z_outside_the_flight_envelope_is_held_to_it(flown_start, replay_cfg):
    assert flown_start(GROUND - 30.0) == (GROUND + 1.0, GROUND + 1.0)
    assert flown_start(replay_cfg.altitude_cap_m + 50.0) == (replay_cfg.altitude_cap_m,) * 2
