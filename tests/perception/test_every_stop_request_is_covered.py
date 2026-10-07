"""The stop cover covers every request.

``pick_viewpoint_set`` puts a pose over each request's own target, whose
view square holds that target, so every request is coverable and the
planner's cover, CP-SAT's or greedy's, leaves none out.
"""

from __future__ import annotations

import random

import pytest

from worlds.perception.viewpoint import ViewpointRequest
from worlds.perception.viewpoint.orthographic import pick_viewpoint_set
from worlds.perception.viewpoint.planner import _solve_greedy, plan_collective_tour


def _requests(seed: int, n: int) -> list[ViewpointRequest]:
    rng = random.Random(seed)
    return [
        ViewpointRequest(
            target_fid=f"f{i}",
            target_xy=(rng.uniform(-400, 400), rng.uniform(-400, 400)),
            altitude_hint_m=rng.uniform(10.0, 80.0),
            picker_knobs={"ortho_ground_z_m": 0.0, "collective_ortho_margin_m": 5.0},
        )
        for i in range(n)
    ]


@pytest.mark.parametrize("seed", range(5))
def test_every_request_is_covered(seed):
    reqs = _requests(seed, 1 + seed * 3)
    keys = [str(i) for i in range(len(reqs))]
    pool = pick_viewpoint_set(reqs, keys)
    assert all(key in cand.coverage for key, cand in zip(keys, pool))
    selected, summary = plan_collective_tour(reqs, (0.0, 0.0))
    assert set().union(*(c.coverage for c in selected)) == set(keys)
    assert summary["n_selected"] == len(selected)
    # The greedy fallback's cover, as CP-SAT returning no solution takes it.
    greedy = _solve_greedy(pool, keys, (0.0, 0.0))
    assert set().union(*(c.coverage for c in greedy)) == set(keys)
