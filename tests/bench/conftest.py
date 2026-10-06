"""The sweep's stand-ins: the engine surface it touches and a segmenter that
sees nothing, and one call that runs ``_compliant_parallel_sweep`` over them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


class SweepLoop:
    """The engine surface the sweep touches, with nothing behind it: no
    Reasoner is alive unless ``alive`` names one, every stop preps to its id,
    every round answers nothing, and the Judge falls through to the post-loop
    forced commit. A test subclasses it to watch or steer one method."""

    def __init__(self, alive=()) -> None:
        self.state = SimpleNamespace(reasoner_alive_rids=set(alive))

    def update_perception(self, **_kw) -> list:
        return []

    def snapshot(self):
        return None

    def advance_at_stop_prep(self, *, stop_id, **_kw):
        return SimpleNamespace(stop_id=stop_id)

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
        return None, None

    def advance_at_stop_finalize(self, **_kw) -> None:
        return None

    def judge_tour_end(self, **_kw):
        return None


class NullSensor:
    """A segmenter that finds nothing in any frame."""

    def detect(self, _obs, _pose_xy, instruction_hint=None) -> list:
        return []


@pytest.fixture
def sweep(monkeypatch, replay_cfg):
    """``sweep(loop, viewpoints, **overrides)`` runs the compliant-parallel
    sweep over ``viewpoints`` with the control's config (``overrides`` set on
    it), no frame cropped, a drone at the origin at 120 m, and a 100 x 100
    block of 2 m cells (``grid_shape``); returns ``(phase_s, late_results)``. ``sweep.Loop``
    and ``sweep.Sensor`` are the stand-ins to subclass."""
    from worlds.bench import run_citynav as rc

    def run(loop, viewpoints, *, sensor=None, description="x", map_name="birmingham_block_1",
            state=None, grid_shape=(100, 100), **overrides):
        monkeypatch.setattr(rc, "crop_observation", lambda *_a, **_k: None)
        for key, value in overrides.items():
            setattr(replay_cfg, key, value)
        tour = viewpoints if hasattr(viewpoints, "viewpoints") else SimpleNamespace(
            viewpoints=list(viewpoints), cursor=0)
        if state is None:
            state = SimpleNamespace(pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0,
                                    step_idx=0, belief_snapshot=None)
        assets = SimpleNamespace(
            bounds=SimpleNamespace(x_min=0.0, y_min=0.0, x_max=200.0, y_max=200.0),
            cell_size_m=2.0, grid_shape=tuple(grid_shape),
        )
        return rc._compliant_parallel_sweep(
            cfg=replay_cfg, state=state, assets=assets,
            episode=SimpleNamespace(map_name=map_name, description=description, episode_id="ep"),
            tile_frame=None, perception=sensor or NullSensor(), search_loop=loop, feature_tour=tour,
        )

    run.Loop = SweepLoop
    run.Sensor = NullSensor
    run.cfg = replay_cfg
    return run
