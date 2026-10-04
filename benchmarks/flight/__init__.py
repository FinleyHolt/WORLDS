"""The flight harness: the paper's method flown by a vehicle.

The CityNav bench computes over teleported stops and replays a legal
trajectory afterwards. A flight is the other way round: a vehicle flies to
each stop the tour names, observes where it is, and one mission stays open
across the stops, the operator's revisions, and the commit.

:mod:`benchmarks.flight.harness` is that mission over the engine in
:mod:`worlds`; :mod:`benchmarks.flight.twin` flies it over the ortho with a
kinematic vehicle; :mod:`benchmarks.flight.stdio_server` drives it from
another process, which is how a ground station flies it on the paper's
quadrotor. Rows land through the same writers and readers as the bench.
"""
