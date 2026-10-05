# worlds/perception/viewpoint: viewpoint picking + tour planning

Turns the Reasoners' per-question viewpoint requests into concrete observation
poses, and picks the minimum-cost set of stops that covers them. Module-per-
sensor: each observation backend has one picker, and `dispatcher.pick_viewpoint`
dispatches by `ViewpointRequest.backend`.

Open first:
- `base.py`: the shared `ViewpointRequest` / `ViewpointResult` /
  `CandidatePose` value objects and the `ViewpointPicker` protocol.
- `orthographic.py`: the picker for the `ortho` backend: a nadir pose over
  the target's centroid at the requested in-band altitude, yaw 0. A view
  request's intent and face have no consumer here; a top-down view has no
  facade to choose.
- `dispatcher.py`: backend dispatch to the right picker, for one pose
  (`pick_viewpoint`) or a coverage set (`pick_viewpoint_set`).
- `planner.py`: the collective-coverage tour planner (`plan_collective_tour`):
  the candidate poses that cover every request with the shortest open path
  from the start through them, by CP-SAT (`add_circuit` plus a coverage
  constraint per request), with a greedy weighted set cover as the fallback.

Paper anchor: viewpoint resolution under the contract κ, and set-cover stop
selection.
