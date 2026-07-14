# worlds/perception/viewpoint — viewpoint picking + tour planning

Turns the Reasoners' per-question viewpoint requests into concrete observation
poses, and picks the minimum-cost set of stops that covers them. Module-per-
sensor: each observation backend has one picker, and `dispatcher.pick_viewpoint`
dispatches by `ViewpointRequest.backend`.

Open first:
- `base.py` — the shared `ViewpointRequest` / result value objects and the
  primitives (voxel grid + raycast, CityRefer prior overlay) the pickers score
  against.
- `orthographic.py` — the picker for the shipped `citynav_native` nadir crop.
- `dispatcher.py` — backend dispatch to the right picker.
- `planner.py` — collective-coverage tour planner: set-cover stop selection
  (CP-SAT + greedy fallback) over a batch of viewpoint requests.

Paper anchor: viewpoint resolution under the contract κ, and set-cover stop
selection.
