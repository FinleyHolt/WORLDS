#!/usr/bin/env bash
# The Roble twin, the Stanford campus district the paper's flights fly
# (roble_block_0), in this tree's tile schema.
#
#   tiles/roble      the district's OSM-only prior (features, nodes, graph,
#                    meta with the georef block); not distributed
#   tiles/roble_v1   the same rows through worlds.bench.bake_osm_tiles:
#                    categorised features, graph, mask cache, scene
#
# The rasters stay in the dataset root ($SEARCH_CITYNAV_DATA):
# data/rgbd_upstream/roble_block_0.{png,tif}. Fly configs/stanford.yaml with
# SEARCH_CITYNAV_TILES=tiles/roble_v1. Needs a GPU for the graph edges (cupy),
# like scripts/bake_data.sh step 2.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
"$PY" -m worlds.bench.bake_osm_tiles --src tiles/roble --out tiles/roble_v1 "$@"
