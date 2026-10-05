# worlds/perception/viewpoint: viewpoint picking + tour planning

Turns the Reasoners' per-question viewpoint requests into concrete observation
poses, and picks the minimum-cost set of stops that covers them.

Open first:
- `base.py`: the `ViewpointRequest` / `ViewpointResult` / `CandidatePose`
  value objects.
- `orthographic.py`: the picker: a nadir pose over the target's centroid at
  the requested in-band altitude, yaw 0, for one request (`pick_viewpoint`)
  or a coverage pool over a batch (`pick_viewpoint_set`). A view request's
  intent and face have no consumer here; a top-down view has no facade to
  choose.
- `planner.py`: the collective-coverage tour planner (`plan_collective_tour`):
  the candidate poses that cover every request with the shortest open path
  from the start through them, by CP-SAT (`add_circuit` plus a coverage
  constraint per request), with a greedy weighted set cover as the fallback.

Paper anchor: viewpoint resolution under the contract κ, and set-cover stop
selection.
