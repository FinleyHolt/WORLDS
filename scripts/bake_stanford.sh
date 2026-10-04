#!/usr/bin/env bash
# The Stanford twin in this tree's tile schema.
#
#   tiles/stanford      the campus OSM-only prior (features, nodes, graph,
#                       meta with the georef block); not distributed
#   tiles/stanford_v1   the same rows through worlds.bench.bake_osm_tiles:
#                       categorised features, graph, mask cache, scene
#
# The rasters stay in the dataset root ($SEARCH_CITYNAV_DATA, default
# ~/datasets/stanford-citynav): data/rgbd_upstream/stanford_block_0.{png,tif}.
# Needs a GPU for the graph edges (cupy), like scripts/bake_data.sh step 2.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
"$PY" -m worlds.bench.bake_osm_tiles --src tiles/stanford --out tiles/stanford_v1 "$@"
