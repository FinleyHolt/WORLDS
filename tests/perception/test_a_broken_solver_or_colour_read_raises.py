"""A broken stop solve or colour read raises; nothing swaps in a substitute.

``ortools`` is a hard dependency and CP-SAT is the method's cover solver, so
a CP-SAT crash or a missing ``ortools`` is a bug that ends the episode
loudly, not a greedy cover recorded beside a manifest that says CP-SAT. A
colour read that fails past its degenerate-input checks raises the same way
rather than leaving every node colourless.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from ortools.sat.python import cp_model

from worlds.perception.viewpoint import ViewpointRequest
from worlds.perception.viewpoint.planner import plan_collective_tour
from worlds.perception.viz import color
from worlds.util.mask_region import MaskRegion


def _requests() -> list[ViewpointRequest]:
    knobs = {"ortho_ground_z_m": 0.0, "collective_ortho_margin_m": 5.0}
    return [
        ViewpointRequest(target_fid=f"f{i}", target_xy=xy, altitude_hint_m=60.0, picker_knobs=knobs)
        for i, xy in enumerate([(0.0, 0.0), (200.0, 0.0), (0.0, 200.0)])
    ]


def test_a_cp_sat_crash_raises(monkeypatch):
    class Crashing(cp_model.CpSolver):
        def Solve(self, *args, **kwargs):  # noqa: N802 - CP-SAT's own name
            raise RuntimeError("solver crashed")

    monkeypatch.setattr(cp_model, "CpSolver", Crashing)
    with pytest.raises(RuntimeError, match="solver crashed"):
        plan_collective_tour(_requests(), (0.0, 0.0))


def test_a_missing_ortools_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "ortools.sat.python", None)
    with pytest.raises(ImportError):
        plan_collective_tour(_requests(), (0.0, 0.0))


def test_a_colour_read_that_fails_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("colour table unreadable")

    monkeypatch.setattr(color, "_posterior", broken)
    rgb = np.full((8, 8, 3), (200, 30, 30), np.uint8)
    with pytest.raises(ValueError, match="colour table unreadable"):
        color.color_from_mask_m6(rgb, MaskRegion.from_full(np.ones((8, 8), bool)))
