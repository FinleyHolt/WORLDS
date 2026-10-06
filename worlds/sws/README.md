# worlds/sws: Structured World State

The Structured World State (SWS) is the object graph `G = (O, E)` the paper
reasons over: nodes are OSM-prior map objects plus runtime detections, edges are
spatial relations. This package builds that graph from the OSM prior, merges
live detections into it as their own nodes, and tags every node's provenance.

Open first:
- `graph/model.py`: `ObjectGraph` / `MapObject` / `SpatialEdge` / `WorldState`.
- `graph/runtime.py`: what perception writes into the graph: match, merge,
  insert, relation update.
- `graph/provenance.py`: prior / prior-confirmed / runtime tags.
- `graph/builder.py`: the prior graph from a block's feature rows, edges included.

`osm_prior.py` files each OSM prior row under its node class by tag family;
`benchmarks/citynav/bake_osm_tiles.py` prebakes the graph per block from those
rows; `scene.py` holds the `LabelMask` tile primitive and the scene sidecar's
reader and writer; `spatial.py` / `geometry.py` are the pure
spatial-geometry helpers the graph and the Find / Inspect tools call
(orientation, compass direction, view-relative frames).

Paper anchor: the Structured World State (SWS) graph.
