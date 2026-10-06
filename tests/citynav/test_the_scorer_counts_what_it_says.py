"""Every number the scorer emits is pinned to its definition, not only SR.

``score_goal_prediction_citynav_native`` is the one scorer every row carries,
``spl_pos_from_path`` the one SPL, and ``classify_referent`` the bucket
``run_report`` prints SR by. Each field below is checked against the formula
its docstring states, on inputs where a neighbouring formula (the other axis,
the other family, the oracle's max instead of its min, another rounding)
gives a different number. ``tests/citynav/test_the_selection_and_the_ring_are_
pinned.py`` pins the ring's edge.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from benchmarks.citynav.run.episode import WorldBounds
from benchmarks.citynav.scoring import (
    _path_length,
    classify_referent,
    score_goal_prediction_citynav_native,
    spl_pos_from_path,
)


@pytest.mark.parametrize("path, length", [
    (None, 0.0), ([], 0.0), ([(3.0, 4.0)], 0.0),
    ([(0.0, 0.0), (3.0, 4.0)], 5.0),
    ([(0.0, 0.0), (3.0, 4.0), (3.0, 10.0)], 11.0),
])
def test_the_path_length_sums_its_legs(path, length):
    assert _path_length(path) == pytest.approx(length)


def test_spl_is_sr_times_the_straight_line_over_the_longer_of_it_and_the_path():
    # Start (3, -7), target (9, 1): L = 10. The path flies 6 east then 8 north
    # then 4 back south: P = 18. SPL = 10 / 18, rounded to 4 places.
    path = [(3.0, -7.0), (9.0, -7.0), (9.0, 1.0), (9.0, -3.0)]
    assert spl_pos_from_path((9.0, 1.0), path, 1) == round(10.0 / 18.0, 4) == 0.5556
    assert spl_pos_from_path((9.0, 1.0), path, 0) == 0.0
    # A path shorter than the straight line (it starts in the ring) is capped at SR.
    assert spl_pos_from_path((9.0, 1.0), [(3.0, -7.0), (3.0, -6.0)], 1) == 1.0
    # A drone that never moved scores its SR.
    assert spl_pos_from_path((9.0, 1.0), [(9.0, -9.0)], 1) == 1.0


def test_every_family_is_scored_on_its_own_pose_and_rounded_to_centimetres():
    m = score_goal_prediction_citynav_native(
        final_pos_xy=(1.234567, 0.0), pred_xy=(0.0, 30.987654), target_xy=(0.0, 0.0),
        pos_trajectory=[(50.0, 0.0), (5.4321, 0.0), (1.234567, 0.0)],
        pred_trajectory=[(0.0, 30.987654), (0.0, 12.3456)],
    )
    assert (m["NE"], m["ne_pos_to_goal"], m["ne_pred_to_goal"]) == (1.23, 1.23, 30.99)
    assert m["min_dist_pos_to_target_m"] == 1.23
    # The pose family hits; the predicted goal misses, but its trajectory's
    # nearest point is inside the ring: the oracle is the minimum, not the max.
    assert (m["SR"], m["sr_pos_to_goal"], m["sr_pred_to_goal"]) == (1, 1, 0)
    assert (m["OSR"], m["osr_pos_to_goal"], m["osr_pred_to_goal"]) == (1, 1, 1)
    assert m["SPL"] is None and m["eval_protocol"] == "citynav_native_upstream_2406.14240"


def test_the_ring_defaults_to_upstreams_20_m():
    m = score_goal_prediction_citynav_native(final_pos_xy=(0.0, 20.5), pred_xy=(0.0, 20.5),
                                             target_xy=(0.0, 0.0))
    assert (m["SR"], m["OSR"]) == (0, 0)
    m = score_goal_prediction_citynav_native(final_pos_xy=(0.0, 20.5), pred_xy=(0.0, 20.5),
                                             target_xy=(0.0, 0.0), success_dist_m=21.0)
    assert (m["SR"], m["OSR"]) == (1, 1)


@pytest.mark.parametrize("description, bucket", [
    ("the red car parked by the gate", "car"),
    ("A white SUV beside the tall building", "car"),       # a vehicle word wins over a building word
    ("the grey building with a flat roof", "building"),
    ("the Museum on the corner", "building"),
    ("the fountain in the square", "other"),
    ("a carpet stall by the bridge", "other"),             # words, not substrings
])
def test_the_referent_bucket_reads_the_instructions_words(description, bucket):
    assert classify_referent(description) == bucket


def test_world_bounds_are_frozen():
    b = WorldBounds(0.0, 0.0, 10.0, 10.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.x_min = 1.0  # type: ignore[misc]
    assert math.isclose(b.x_max - b.x_min, 10.0)
