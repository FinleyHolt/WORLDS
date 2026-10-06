# worlds/sws/graph: the SWS object graph

The Structured World State graph `G = (O, E)`: nodes are OSM-prior map objects
plus runtime SAM detections, edges are spatial relations. This directory holds
the model, its construction, its I/O, and what perception writes into the
graph during a tour: match, merge, insert, relation update (`runtime.py`).

Open first:
- `model.py`: `ObjectGraph` / `MapObject` / `SpatialEdge` / `WorldState`.
- `provenance.py`: the `PRIOR` / `PRIOR_CONFIRMED` / `RUNTIME` node states.
  A detection is never folded into a prior node; it is its own node beside
  the map object it sits on.
- `builder.py`: the prior graph from a block's feature rows
  (`build_object_graph`), with its contains / overlaps / adjacent edges.
- `runtime.py`: runtime-detection upsert: a tracked detection matches its
  earlier node or becomes a new `detected_<N>` node, and its edges come from
  the same rule table as the bake's.

Supporting: `edge_ops.py` (the relation rule table the bake and the upsert
share), `io.py` (the binary graph format: `_graph.npz` edge columns plus
`_nodes.json`), `cell_index.py` (sparse footprint cells), `mask_cache.py`
(the footprint stack edges are computed against), `mask_belief.py` (the
per-voxel belief over a tracked detection's footprint), `classmap.py`
(voxel-set helpers for the track matcher).

Paper anchor: the Structured World State (SWS) graph; every node carries
`provenance`.
