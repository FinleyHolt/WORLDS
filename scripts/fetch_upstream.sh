#!/usr/bin/env bash
# Fetch the upstream CityNav data into $CITYNAV_ROOT. Nothing is redistributed
# here; this pulls from the original sources.
#
# Layout produced (consumed by worlds/bench/paths.py):
#   $CITYNAV_ROOT/data/citynav/*.json        episode splits (CityNav, Lee et al.)
#   $CITYNAV_ROOT/data/cityrefer/objects.json landmark catalogue (CityRefer)
#   $CITYNAV_ROOT/raw_ply/{train,test}/*.ply  SensatUrban block point clouds
set -euo pipefail
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
mkdir -p "$CITYNAV_ROOT/data/citynav" "$CITYNAV_ROOT/data/cityrefer" "$CITYNAV_ROOT/raw_ply"

cat <<EOF
Fetch these into $CITYNAV_ROOT:

  CityNav splits + protocol  -> data/citynav/citynav_*.json
      https://github.com/water-cookie/citynav   (Lee et al., arXiv:2406.14240)
  CityRefer objects.json     -> data/cityrefer/objects.json
      https://github.com/ATR-DBI/CityRefer
  SensatUrban block PLYs      -> raw_ply/{train,test}/*.ply
      https://github.com/QingyongHu/SensatUrban

Then run: scripts/bake_data.sh
EOF
