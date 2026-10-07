"""The 3D track matcher's z gate: two z ranges match when they overlap or
lie within ``Z_GAP_MAX_M`` of each other, whichever is above."""

from __future__ import annotations

import pytest

from worlds.sws.graph.runtime_match import Z_GAP_MAX_M
from worlds.sws.graph.voxels import z_ranges_compatible


@pytest.mark.parametrize("sam, cand, ok", [
    ((0.0, 3.0), (2.0, 5.0), True),    # overlapping
    ((0.0, 1.0), (3.0, 5.0), True),    # the detection 2.0 m below
    ((0.0, 1.0), (3.01, 5.0), False),  # just past the gap, below
    ((7.0, 9.0), (3.0, 5.0), True),    # the detection 2.0 m above
    ((7.5, 9.0), (3.0, 5.0), False),   # past the gap, above
])
def test_the_z_gate_admits_a_gap_up_to_its_maximum(sam, cand, ok):
    assert Z_GAP_MAX_M == 2.0
    assert z_ranges_compatible(sam, cand, gap_max_m=Z_GAP_MAX_M) is ok
