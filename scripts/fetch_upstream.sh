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
#   $CITYNAV_ROOT/data/cityrefer/objects.json landmark catalogue (CityRefer); the
#                                             scorer's answer key, read by no model input
#   $CITYNAV_ROOT/raw_ply/{train,test}/*.ply  SensatUrban block point clouds
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/load_env.sh"
CITYNAV_ROOT="${CITYNAV_ROOT:-$HOME/datasets/citynav}"
mkdir -p "$CITYNAV_ROOT/data/citynav" "$CITYNAV_ROOT/data/cityrefer" "$CITYNAV_ROOT/raw_ply"

# CityNav at the commit third_party/citynav pins. Its scripts/download_data.sh
# fetches one archive holding both data/citynav/ and data/cityrefer/.
CITYNAV_REPO="https://github.com/water-cookie/citynav"
CITYNAV_COMMIT="372ecbd1df58b46ffaad91c118c4838b88b87710"
CITYNAV_DATA_URL="https://www.dropbox.com/scl/fi/ekbogjn2ptxdde2gik6nx/data.tar.gz?rlkey=oq5smcqlbgc6do5mcowetj3mp&st=gx563bhw&dl=0"

# sha256 of every file the harness reads from that archive, as the paper's
# runs read them.
PINNED_SHA256="
deabcd13164492b5c6aecdbb72490fd864c25d4169b3975c3cf8f90e3e73d66d  data/citynav/citynav_test_unseen.json
0f6c83e038748087abe2d6ce736deb03b207ab6f33383f346910c59430007909  data/citynav/citynav_test_unseen_easy.json
5425954e8e2f5c1e4e0795d173c3f153581819461a3be2a35dbf01ca547264da  data/citynav/citynav_test_unseen_medium.json
1c6273e36878f663a825981d0be8a24ffebd2cb49d037c6992e40d05d094238c  data/citynav/citynav_test_unseen_hard.json
bfaabed32d56aad723dfeedf9a95a0db47b35d64264b4432c5cc37b8ad1cb245  data/citynav/citynav_train_seen.json
2e883c53f97ac60ffcdfb3db4a88ad02717088592efff37475faf27c465dc894  data/citynav/citynav_val_seen.json
40a01968e5095a8555b7a262f21da606b7792263ffb95e7e2bc9cc71239f7c83  data/citynav/citynav_val_seen_easy.json
9c0d8487dcd336492b5391b74aa349994c7e2cf6c989e757f9a7bf3a4642d721  data/citynav/citynav_val_seen_medium.json
08a4f90d30287cd654448e4af4436986b448f1abb0899eae4f5ec720ab5b7dca  data/citynav/citynav_val_seen_hard.json
721ddd3fbeb28cd741ddbce5f925addbaf8dd43b48fe439ccee77bb3fae004ad  data/citynav/citynav_val_unseen.json
94253082a2fb16263f6224c0df25506dcd9f66dd19a022b00e131dc87d139609  data/citynav/citynav_val_unseen_easy.json
4bbf40260aeb01d5f01fcb542ca721b5353135f2f96b2c7378af77c975dc1da9  data/citynav/citynav_val_unseen_medium.json
09fc796758ff276e4cb488e40ff9d9aa0c7c3520c0ecb5ec97db893e0e19d761  data/citynav/citynav_val_unseen_hard.json
f71ef8117f34434b77b9f608a6232a2efd48553db0d922974d91e17babd7bf74  data/cityrefer/objects.json
"

cat <<EOF
Place these under $CITYNAV_ROOT:

  CityNav splits + CityRefer objects.json -> data/citynav/, data/cityrefer/
      $CITYNAV_REPO at $CITYNAV_COMMIT (Lee et al., arXiv:2406.14240)
      its scripts/download_data.sh fetches $CITYNAV_DATA_URL
      (unpack it so data/citynav/ and data/cityrefer/ land under $CITYNAV_ROOT)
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
