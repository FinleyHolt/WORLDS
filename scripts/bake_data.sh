#!/usr/bin/env bash
# Bake the runtime data from the upstream fetch (scripts/fetch_upstream.sh).
# Produces, where the runtime reads them (benchmarks/citynav/paths.py, same names and
# defaults):
#   $SEARCH_CITYNAV_RGBD_DIR, default $CITYNAV_ROOT/data/rgbd_upstream:
#       <block>.{tif,png}   nadir RGBD rasters (the observation)
#       SHA256SUMS          their checksums, which the run manifest records
#   $SEARCH_CITYNAV_TILES, default tiles/citynav_2m_osmv3_v1:
#       <block>_*           the SWS graph, nodes, mask cache, grouped features
#                           and meta per block, baked from the OSM-only prior
#                           $SRC_TILES_DIR, default tiles/citynav_2m_osmv3
# It runs from the repo root wherever it is called from, so a relative path is
# relative to the repo.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
. scripts/load_env.sh
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
TARGET_DIR="${SEARCH_CITYNAV_RGBD_DIR:-$CITYNAV_ROOT/data/rgbd_upstream}"
SRC_TILES_DIR="${SRC_TILES_DIR:-tiles/citynav_2m_osmv3}"
TILES_DIR="${SEARCH_CITYNAV_TILES:-tiles/citynav_2m_osmv3_v1}"
PY="${PY:-python3}"

echo "Step 1/2: rasterize SensatUrban PLYs -> $TARGET_DIR (upstream PDAL/GDAL, 0.1 m/px)"
# Runs upstream's exact rasterizer from the pinned third_party/citynav
# submodule (git clone --recursive, or: git submodule update --init). It needs
# its own pdal env; the guard below prints how to build it and how to point
# RASTERIZE_ENV at it.
RASTERIZE_PY="${RASTERIZE_PY:-$REPO_ROOT/third_party/citynav/rasterize.py}"
[ -f "$RASTERIZE_PY" ] || {
  echo "ERROR: $RASTERIZE_PY missing; initialize the upstream submodule:" >&2
  echo "  git submodule update --init" >&2
  exit 1
}
# RASTERIZE_ENV is a python BINARY PATH, not an env name; the script never
# calls `micromamba run` itself. It is checked up front, because the `worlds`
# env that $PY defaults to has no pdal.
RASTERIZE_ENV="${RASTERIZE_ENV:-$PY}"
"$RASTERIZE_ENV" -c 'import pdal, rasterio, PIL' 2>/dev/null || {
  echo "ERROR: '$RASTERIZE_ENV' is missing pdal, rasterio, or pillow. Step 1" >&2
  echo "       needs its own env (pdal is conda-forge-only and not in the" >&2
  echo "       'worlds' env):" >&2
  echo "         micromamba create -y -f $REPO_ROOT/scripts/rasterize.lock.yml" >&2
  echo "       then re-run with that env's python:" >&2
  echo "         RASTERIZE_ENV=\"\$(micromamba run -n rasterize which python)\" $0" >&2
  exit 1
}
mkdir -p "$TARGET_DIR"
# The upstream script takes POSITIONAL args (ply_dir out_dir) and rglobs
# ply_dir itself (covering raw_ply/{train,test}); it skips upstream's
# corrupt-block blacklist internally.
"$RASTERIZE_ENV" "$RASTERIZE_PY" "$CITYNAV_ROOT/raw_ply" "$TARGET_DIR"
ls "$TARGET_DIR"/*.png >/dev/null 2>&1 || {
  echo "ERROR: rasterize produced no tiles under $TARGET_DIR (are the" >&2
  echo "       SensatUrban PLYs under $CITYNAV_ROOT/raw_ply/{train,test}/?)" >&2
  exit 1
}
# The rasters' identity in every run manifest (run_manifest.ortho_raster_sums).
(cd "$TARGET_DIR" && sha256sum -- *.png *.tif > SHA256SUMS)

echo "Step 2/2: bake the SWS graphs from the OSM prior ($SRC_TILES_DIR -> $TILES_DIR; edges on the GPU when cupy finds one, else numpy)"
ls "$SRC_TILES_DIR"/*_features.json >/dev/null 2>&1 || {
  echo "ERROR: no OSM prior tiles under $SRC_TILES_DIR (the tags-verbatim bake)." >&2
  exit 1
}
"$PY" -m benchmarks.citynav.bake_osm_tiles --src "$SRC_TILES_DIR" --out "$TILES_DIR" "$@"

echo "Done: rasters in $TARGET_DIR, the bake in $TILES_DIR."
echo "Next: worlds-bench --check, then the runs in the README's"
echo "\"Reproducing the CityNav results\" (a smoke run first: worlds-bench --workers 2 --limit 2 --out-dir output/smoke)."
