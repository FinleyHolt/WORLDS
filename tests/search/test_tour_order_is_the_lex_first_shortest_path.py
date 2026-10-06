"""The tour visits its stops in the shortest open path from the start pose.

Among orders of equal length (summed leg by leg from the start, in floating
point) the lexicographically first stop order wins, so a tie never depends
on the solver. Stop poses sit on the 5 m action lattice, where equal-length
orders are common; the oracle is every permutation, scanned in
lexicographic order. Past twenty stops the order is a 2-opt local optimum.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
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


def _calls_and_cpu_s(fn) -> tuple[int, float]:
    """How many Python and C calls ``fn`` makes, and the CPU it spends:
    the work it does, read the same whatever else the machine is running."""
    calls = [0]

    def count(_frame, event, _arg):
        if event in ("call", "c_call"):
            calls[0] += 1

    t0 = time.process_time()
    sys.setprofile(count)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return calls[0], time.process_time() - t0


def test_eleven_and_sixteen_stops_order_in_bounded_work():
    """The exact order is a table fill over subsets plus one walk down it,
    not a search over orders: a few hundred calls per stop count, whatever
    the instance (a permutation scan of 11 stops makes forty million), and
    well under the CPU seconds a flight could spare."""
    rng = random.Random(2)
    for n, max_calls in ((11, 2_000), (16, 4_000)):
        stops = _stops([(rng.uniform(-400, 400), rng.uniform(-400, 400)) for _ in range(n)])
        got: list = []
        calls, cpu_s = _calls_and_cpu_s(lambda: got.extend(shortest_hamiltonian_path(stops, start_xy=(0.0, 0.0))))
        assert calls < max_calls and cpu_s < 5.0, (n, calls, cpu_s)
        assert sorted(s.stop_id for s in got) == sorted(s.stop_id for s in stops)


def test_past_twenty_stops_the_order_is_one_no_reversal_shortens():
    """Above the exact solver's ceiling (twenty stops) the order is a
    nearest-neighbour seed improved by 2-opt: every stop is visited once, and
    reversing any run of the path does not shorten it."""
    rng = random.Random(5)
    stops = _stops([(rng.uniform(-400, 400), rng.uniform(-400, 400)) for _ in range(24)])
    got = shortest_hamiltonian_path(stops, start_xy=(0.0, 0.0))
    assert sorted(s.stop_id for s in got) == sorted(s.stop_id for s in stops)
    assert [s.stop_id for s in shortest_hamiltonian_path(stops, start_xy=(0.0, 0.0))] == [s.stop_id for s in got]
    length = _length((0.0, 0.0), got)
    for i in range(len(got)):
        for k in range(i + 1, len(got)):
            reversed_run = got[:i] + got[i:k + 1][::-1] + got[k + 1:]
            assert _length((0.0, 0.0), reversed_run) >= length - 1e-6, (i, k)
