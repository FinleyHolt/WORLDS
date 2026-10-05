"""One log line per stop says where its wall went, and the row sums them.

The sweep batches its phases across stops (every render, then every
segment), so a stop's line is five named accumulators, and the episode row
carries their sums under ``metrics.phase_s`` for the speed table.
"""
from __future__ import annotations

import logging
import re
import types

from worlds.bench import run_citynav as rc
from worlds.bench.feature_tour import TourViewpoint

_LINE = re.compile(
    r"stop=(?P<fid>\S+) render=\d+\.\d{2} segment=\d+\.\d{2} "
    r"project=\d+\.\d{2} fold=\d+\.\d{2} examine=\d+\.\d{2}$"
)


class _Loop:
    """The engine surface the sweep touches, with nothing behind it."""

    def __init__(self) -> None:
        self.state = types.SimpleNamespace(reasoner_alive_rids=set())

    def update_perception(self, **_kw) -> list:
        return []

    def snapshot(self):
        return None

    def advance_at_stop_prep(self, *, stop_id, **_kw):
        return types.SimpleNamespace(stop_id=stop_id)

    def advance_at_stop_finalize(self, **_kw) -> None:
        return None

    def close_stop_round(self) -> None:
        return None

    def judge_tour_end(self, **_kw):
        return None  # falls through to the post-loop forced commit


class _Sensor:
    def detect(self, _obs, _pose_xy, instruction_hint=None) -> list:
        return []


def test_each_stop_logs_its_phases_and_the_sweep_returns_the_sums(
    monkeypatch, caplog
):
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    monkeypatch.setattr(rc, "crop_observation", lambda *_a, **_k: None)
    cfg = rc.RunConfig(
        planner="tour", fov_m=0.0, sensor="nadir_1008_90", tile_scope="per_block",
        compliant_parallel=True, observation_backend="ortho",
    )
    tour = types.SimpleNamespace(
        viewpoints=[
            TourViewpoint(fid="osm_a", xy=(10.0, 20.0), prob=0.5),
            TourViewpoint(fid="osm_b", xy=(40.0, 50.0), prob=0.5),
        ],
        cursor=0,
    )
    state = types.SimpleNamespace(
        pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0, step_idx=0,
        belief_snapshot=None,
    )
    assets = types.SimpleNamespace(
        raster=None, bounds=types.SimpleNamespace(x_min=0.0, y_min=0.0),
        cell_size_m=2.0, grid_shape=(10, 10),
    )
    episode = types.SimpleNamespace(map_name="birmingham_block_0", description="x")
    caplog.set_level(logging.INFO, logger=rc.log.name)

    phase_s, _late = rc._compliant_parallel_sweep(
        cfg=cfg, state=state, assets=assets, episode=episode, tile_frame=None,
        perception=_Sensor(), search_loop=_Loop(), feature_tour=tour,
    )

    assert set(phase_s) == set(rc._STOP_PHASES)
    assert all(isinstance(v, float) and v >= 0.0 for v in phase_s.values())
    lines = [m for m in map(_LINE.search, caplog.messages) if m]
    assert sorted(m.group("fid") for m in lines) == ["osm_a", "osm_b"], caplog.messages
