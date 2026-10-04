# worlds/sws: Structured World State

The Structured World State (SWS) is the object graph `G = (O, E)` the paper
reasons over: nodes are OSM-prior map objects plus runtime detections, edges are
spatial relations. This package builds that graph, merges live detections into
it, and tags every node's provenance: things neither the config nor the
upstream CityNav submodule provide. CityNav ships raw tiles and labels; this
package adds the relational world model and the runtime-detection merge on top.

Open first:
- `graph/model.py`: `ObjectGraph` / `MapObject` / `SpatialEdge` / `WorldState`.
- `graph/runtime.py`: prior seeding + runtime-detection upsert (the merge).
- `graph/provenance.py`: prior / prior-confirmed / runtime tags.
- `graph/builder.py`: offline bake of the prior graph from `features.json`.

`worlds/bench/bake_osm_tiles.py` prebakes the graph per block; `scene.py` holds the
`LabelMask` tile primitive; `spatial.py` / `geometry.py` are the pure
spatial-geometry helpers the Reasoners' Interpret-Ground-Ask steps call.

Paper anchor: the Structured World State (SWS) graph.
