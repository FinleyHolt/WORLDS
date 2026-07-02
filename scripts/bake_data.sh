#!/usr/bin/env bash
# Bake the runtime data from the upstream fetch (scripts/fetch_upstream.sh).
# Produces, under $CITYNAV_ROOT and ./tiles/citynav_2m:
#   data/rgbd_upstream/*.{tif,png}      nadir RGBD rasters (citynav_native observation)
#   tiles/citynav_2m/*_features.json    + _meta.json + _scene.npz   (from CityRefer)
#   tiles/citynav_2m/*_graph.npz        + _nodes.json               (the SWS graph)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
# Default matches the runner's default tiles dir (worlds/bench/paths.py).
TILES_DIR="${TILES_DIR:-tiles/citynav_2m}"
WORKERS="${WORKERS:-8}"
PY="${PY:-python3}"
mkdir -p "$TILES_DIR"

echo "Step 1/3: rasterize SensatUrban PLYs -> data/rgbd_upstream (upstream PDAL/GDAL, 0.1 m/px)"
# Runs upstream's exact rasterizer from the pinned third_party/citynav
# submodule (git clone --recursive, or: git submodule update --init).
# Needs a pdal+rasterio+pillow env (pdal is conda-forge-only):
#   micromamba create -n rasterize -c conda-forge pdal python=3.10
#   micromamba run -n rasterize pip install rasterio pillow
# then point RASTERIZE_ENV at that env's python binary:
#   RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
RASTERIZE_PY="${RASTERIZE_PY:-$REPO_ROOT/third_party/citynav/rasterize.py}"
[ -f "$RASTERIZE_PY" ] || {
  echo "ERROR: $RASTERIZE_PY missing — initialize the upstream submodule:" >&2
  echo "  git submodule update --init" >&2
  exit 1
}
TARGET_DIR="$CITYNAV_ROOT/data/rgbd_upstream"; mkdir -p "$TARGET_DIR"
# The upstream script takes POSITIONAL args (ply_dir out_dir) and rglobs
# ply_dir itself (covering raw_ply/{train,test}); it skips upstream's
# corrupt-block blacklist internally.
"${RASTERIZE_ENV:-$PY}" "$RASTERIZE_PY" "$CITYNAV_ROOT/raw_ply" "$TARGET_DIR"
ls "$TARGET_DIR"/*.png >/dev/null 2>&1 || {
  echo "ERROR: rasterize produced no tiles under $TARGET_DIR (are the"
  echo "SensatUrban PLYs under $CITYNAV_ROOT/raw_ply/{train,test}/?)" >&2
  exit 1
}

echo "Step 2/3: bake _features.json + _meta.json + _scene.npz from CityRefer objects.json"
"$PY" -m worlds.bench.bake_citynav_features --skip-corrupt --tiles-dir "$TILES_DIR" "$@"

echo "Step 3/3: bake SWS graphs (_graph.npz + _nodes.json; classmap builds on first run)"
SEARCH_CITYNAV_TILES="$TILES_DIR" "$PY" -m worlds.sws.ingest.bake_graphs --tiles-dir "$TILES_DIR" --workers "$WORKERS"

echo "Done. Set CITYNAV_ROOT=$CITYNAV_ROOT and tiles dir $TILES_DIR, then run: worlds-bench --split test_unseen"
