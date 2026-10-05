"""The scored trajectory starts at the episode's start pose, and SPL is always defined.

Upstream CityNav logs the start pose as the trajectory's first entry before
any action (``gsamllavanav/evaluate.py::run_episodes_batch``) and takes OSR
as the minimum distance over that trajectory (``eval_goal_predictor``). A
replay that began logging at the first action dropped the start: an episode
that starts inside the ring and flies out read OSR 0. SPL (Anderson et al.,
which upstream does not ship) is ``SR * L / max(L, P)`` with ``L`` the
start-to-target distance and ``P`` the planar path flown, so a drone that
never moves scores its SR, never a missing value.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from worlds.bench.flight_model import FlightModelConfig
from worlds.bench.run_citynav import RunConfig, _finish_episode, _synthesize_compliant_trajectory


def _score(tmp_path, monkeypatch, *, start, target, stops, commit):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    cfg = RunConfig()
    cfg.flight_model = FlightModelConfig()
    cfg.max_steps = 200
    state = SimpleNamespace(
        pose_xy=start, altitude_m=50.0, heading_deg=0.0, visited_xy=[],
        graph=SimpleNamespace(nodes={}),
        belief_snapshot=SimpleNamespace(
            confirmed_target_xy=commit, committed_descent_xy=None,
            lock_step=0, terminate_step=None,
        ),
    )
    state.record_visit = lambda: state.visited_xy.append(state.pose_xy)
    episode = SimpleNamespace(
        episode_id="unit::0", map_name="unit_block_0", description="the car",
        start_xy=start, target_xy=target,
    )
    tour = SimpleNamespace(viewpoints=[
        SimpleNamespace(xy=xy, altitude_m=50.0, fid=f"stop_{i:03d}") for i, xy in enumerate(stops)
    ])
    steps = _synthesize_compliant_trajectory(
        cfg=cfg, state=state, episode=episode, feature_tour=tour,
        start_pose_xyh=(start[0], start[1], 0.0), start_alt=50.0,
    )
    return _finish_episode(cfg=cfg, episode=episode, state=state, steps_taken=steps,
                           phase_s={}, compile_s=0.0)


def test_a_flight_that_leaves_the_ring_it_started_in_reached_it(tmp_path, monkeypatch):
    rec = _score(tmp_path, monkeypatch, start=(0.0, 0.0), target=(0.0, -18.0),
                 stops=[(0.0, 60.0)], commit=(0.0, 60.0))
    m = rec["metrics"]
    assert rec["visited_xy"][0] == [0.0, 0.0]
    assert len(rec["visited_xy"]) == m["steps_taken"] + 1
    assert (m["SR"], m["OSR"], m["spl_pos"]) == (0, 1, 0.0)


def test_a_drone_that_never_moves_scores_its_sr_as_spl(tmp_path, monkeypatch):
    rec = _score(tmp_path, monkeypatch, start=(0.0, 0.0), target=(0.0, -18.0),
                 stops=[], commit=(0.0, 0.0))
    m = rec["metrics"]
    assert m["steps_taken"] == 0
    assert (m["SR"], m["OSR"], m["spl_pos"]) == (1, 1, 1.0)


def test_spl_divides_the_straight_line_by_the_path_from_the_start(tmp_path, monkeypatch):
    # North 50 m to a stop, then back south 50 m to a commit beside the
    # start: L = 10 m to the target, P = 100 m flown, SR = 1.
    rec = _score(tmp_path, monkeypatch, start=(0.0, 0.0), target=(0.0, -10.0),
                 stops=[(0.0, 50.0)], commit=(0.0, 0.0))
    m = rec["metrics"]
    assert m["SR"] == 1 and math.dist(rec["final_pos_xy"], (0.0, 0.0)) < 1e-6
    assert m["spl_pos"] == 0.1
