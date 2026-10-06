#!/usr/bin/env bash
# The Roble twin, the Stanford campus district the paper's flights fly
# (roble_block_0), in this tree's tile schema.
#
#   tiles/roble      the district's OSM-only prior (features, nodes, graph,
#                    meta with the georef block); not distributed
#   tiles/roble_v1   the same rows through benchmarks.citynav.bake_osm_tiles:
#                    categorised features, graph, nodes, mask cache, meta
#
# The rasters stay in the dataset root ($CITYNAV_ROOT):
# data/rgbd_upstream/roble_block_0.{png,tif}. Fly configs/stanford.yaml with
# SEARCH_CITYNAV_TILES=tiles/roble_v1. The graph edges take the GPU when cupy
# finds one and an exact numpy matmul otherwise, as scripts/bake_data.sh step 2.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. scripts/load_env.sh
PY="${PY:-python}"
"$PY" -m benchmarks.citynav.bake_osm_tiles --src tiles/roble --out tiles/roble_v1 "$@"
