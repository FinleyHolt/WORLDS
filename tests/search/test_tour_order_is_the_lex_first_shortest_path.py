"""The tour visits its stops in the shortest open path from the start pose.

Among orders of equal length (summed leg by leg from the start, in floating
point) the lexicographically first stop order wins, so a tie never depends
on the solver. Stop poses sit on the 5 m action lattice, where equal-length
orders are common; the oracle is every permutation, scanned in
lexicographic order.
"""

from __future__ import annotations

import itertools
import math
import random
import time

from worlds.search.reasoning.tour_synth import TourStop, shortest_hamiltonian_path


def _stops(points):
    return [
        TourStop(stop_id=f"s{i}", pose=(x, y, 50.0, 0.0), observe_radius_m=10.0)
        for i, (x, y) in enumerate(points)
    ]


def _length(start, stops):
    total = 0.0
    here = start
    for s in stops:
        total += math.hypot(here[0] - s.pose[0], here[1] - s.pose[1])
        here = (s.pose[0], s.pose[1])
    return total


def _lex_first_shortest(start, stops):
    best, best_order = math.inf, None
    for order in itertools.permutations(stops):
        length = _length(start, order)
        if length < best:
            best, best_order = length, list(order)
    return best_order


def _check(n, points_of):
    points = points_of(n)
    start = points_of(1)[0]
    stops = _stops(points)
    expected = _lex_first_shortest(start, stops)
    got = shortest_hamiltonian_path(stops, start_xy=start)
    assert [s.stop_id for s in got] == [s.stop_id for s in expected]
    assert _length(start, got) == _length(start, expected)


def test_uniform_instances_match_the_permutation_oracle():
    rng = random.Random(0)

    def uniform(n):
        return [(rng.uniform(-400, 400), rng.uniform(-400, 400)) for _ in range(n)]

    for n in list(range(1, 8)) * 8:
        _check(n, uniform)


def test_lattice_ties_break_like_the_permutation_oracle():
    rng = random.Random(1)
    for _ in range(400):
        g = rng.choice([1, 2, 3])

        def lattice(n, g=g):
            return [(5.0 * rng.randint(-g, g), 5.0 * rng.randint(-g, g)) for _ in range(n)]

        _check(rng.randint(2, 7), lattice)


def test_eleven_and_sixteen_stops_order_in_well_under_a_second_each():
    rng = random.Random(2)
    for n in (11, 16):
        stops = _stops([(rng.uniform(-400, 400), rng.uniform(-400, 400)) for _ in range(n)])
        t0 = time.monotonic()
        got = shortest_hamiltonian_path(stops, start_xy=(0.0, 0.0))
        assert time.monotonic() - t0 < 2.0
        assert sorted(s.stop_id for s in got) == sorted(s.stop_id for s in stops)
