#!/usr/bin/env bash
# Scaffold $CITYNAV_ROOT and print the download manifest (nothing is
# auto-downloaded; SensatUrban is registration-gated). Nothing is
# redistributed here; you pull each dataset from its original source.
#
# Layout produced (consumed by worlds/bench/paths.py):
#   $CITYNAV_ROOT/data/citynav/*.json        episode splits (CityNav, Lee et al.)
#   $CITYNAV_ROOT/data/cityrefer/objects.json landmark catalogue (CityRefer)
#   $CITYNAV_ROOT/raw_ply/{train,test}/*.ply  SensatUrban block point clouds
set -euo pipefail
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
mkdir -p "$CITYNAV_ROOT/data/citynav" "$CITYNAV_ROOT/data/cityrefer" "$CITYNAV_ROOT/raw_ply"

cat <<EOF
Place these under $CITYNAV_ROOT:

  CityNav splits + protocol  -> data/citynav/citynav_*.json
      https://github.com/water-cookie/citynav   (Lee et al., arXiv:2406.14240)
  CityRefer objects.json     -> data/cityrefer/objects.json
      https://github.com/ATR-DBI/CityRefer
  SensatUrban block PLYs      -> raw_ply/{train,test}/*.ply
      https://github.com/QingyongHu/SensatUrban   (request access via the SensatUrban form)

Then run: scripts/bake_data.sh
EOF
