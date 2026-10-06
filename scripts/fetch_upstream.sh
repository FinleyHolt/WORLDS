#!/usr/bin/env bash
# Scaffold $CITYNAV_ROOT, print where each upstream source goes, and check
# every pinned file already in place against its sha256. Nothing is
# downloaded here (SensatUrban is registration-gated) and nothing is
# redistributed; you pull each dataset from its original source.
#
# The episode selection depends on the exact split file: the shared 1,000 are
# positions 2656..3655 of a seed-1234 shuffle of the split's rows, so a split
# file with different rows (a 5,281-row variant of test_unseen exists) draws
# a different 1,000. The paper's files are pinned below by sha256; a mismatch
# exits 1.
#
# Layout produced (consumed by benchmarks/citynav/paths.py):
#   $CITYNAV_ROOT/data/citynav/*.json         episode splits (CityNav, Lee et al.)
#   $CITYNAV_ROOT/raw_ply/{train,test}/*.ply  SensatUrban block point clouds
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/load_env.sh"
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
mkdir -p "$CITYNAV_ROOT/data/citynav" "$CITYNAV_ROOT/raw_ply"

# CityNav at the commit third_party/citynav pins. Its scripts/download_data.sh
# fetches one archive holding data/citynav/.
CITYNAV_REPO="https://github.com/water-cookie/citynav"
CITYNAV_COMMIT="372ecbd1df58b46ffaad91c118c4838b88b87710"
CITYNAV_DATA_URL="https://www.dropbox.com/scl/fi/ekbogjn2ptxdde2gik6nx/data.tar.gz?rlkey=oq5smcqlbgc6do5mcowetj3mp&st=gx563bhw&dl=0"

# sha256 of the split the paper's runs read from that archive.
PINNED_SHA256="
deabcd13164492b5c6aecdbb72490fd864c25d4169b3975c3cf8f90e3e73d66d  data/citynav/citynav_test_unseen.json
"

cat <<EOF
Place these under $CITYNAV_ROOT:

  CityNav splits                          -> data/citynav/
      $CITYNAV_REPO at $CITYNAV_COMMIT (Lee et al., arXiv:2406.14240)
      its scripts/download_data.sh fetches $CITYNAV_DATA_URL
      (unpack it so data/citynav/ lands under $CITYNAV_ROOT)
  SensatUrban block PLYs                  -> raw_ply/{train,test}/*.ply
      https://github.com/QingyongHu/SensatUrban   (request access via the SensatUrban form)

Then run: scripts/bake_data.sh

Pinned files under $CITYNAV_ROOT:
EOF

if command -v sha256sum >/dev/null 2>&1; then
  digest() { sha256sum "$1" | cut -d' ' -f1; }
else
  digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

mismatched=0
while read -r want rel; do
  [ -n "$want" ] || continue
  path="$CITYNAV_ROOT/$rel"
  if [ ! -f "$path" ]; then
    echo "  missing   $rel"
  elif [ "$(digest "$path")" = "$want" ]; then
    echo "  ok        $rel"
  else
    echo "  MISMATCH  $rel (expected sha256 $want)"
    mismatched=$((mismatched + 1))
  fi
done <<< "$PINNED_SHA256"

if [ "$mismatched" -gt 0 ]; then
  echo "ERROR: $mismatched file(s) differ from the pinned upstream release; a run on them" >&2
  echo "       draws different episodes from the paper's." >&2
  exit 1
fi
