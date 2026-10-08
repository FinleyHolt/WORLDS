# worlds/sws/graph: the SWS object graph

The Structured World State graph `G = (O, E)`: nodes are OSM-prior map objects
plus runtime SAM detections, edges are spatial relations. This directory holds
the model, its construction, and what perception writes into the
graph during a tour: match, merge, insert, relation update (`runtime.py`).

Open first:
- `model.py`: `ObjectGraph` / `MapObject` / `SpatialEdge`.
- `provenance.py`: the `PRIOR` / `PRIOR_CONFIRMED` / `RUNTIME` node states.
  A detection is never folded into a prior node; it is its own node beside
  the map object it sits on.
- `builder.py`: the prior graph from a block's feature rows
  (`build_object_graph`, run at episode load), with its contains / overlaps /
  adjacent edges and its mask cache.
- `runtime.py`: runtime-detection upsert: a tracked detection matches its
  earlier node or becomes a new `detected_<N>` node, and its edges come from
  the same rule table as the prior graph's build.

Supporting: `edge_ops.py` (the relation rule table the prior graph's build and the
upsert share), `cell_index.py` (sparse footprint cells), `mask_cache.py`
(the footprint stack edges are computed against), `voxels.py`
(voxel-set helpers for the track matcher).

Paper anchor: the Structured World State (SWS) graph; every node carries
`provenance`.
