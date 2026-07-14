# worlds/sws/graph — the SWS object graph

The Structured World State graph `G = (O, E)`: nodes are OSM-prior map objects
plus runtime SAM detections, edges are spatial relations. This directory holds
the model, its construction, its I/O, and the prior-seed / runtime-detection
merge that keeps the graph live during a tour.

Open first:
- `model.py` — `ObjectGraph` / `MapObject` / `SpatialEdge` / `WorldState`.
- `provenance.py` — the `PRIOR` / `PRIOR_CONFIRMED` / `RUNTIME` node tags.
- `builder.py` — offline bake of the prior graph from `features.json`.
- `runtime.py` — runtime-detection upsert (shares the mask-based edge-build path
  with the bake).

Supporting: `io.py` (load / save / concat), `edge_ops.py` (spatial-relation
rules), `classmap.py` (label ↔ class-code mapping), `mask_cache.py` /
`mask_belief.py` (per-node mask sidecars and the belief raster).

Paper anchor: the Structured World State (SWS) graph; every node carries
`provenance`.
