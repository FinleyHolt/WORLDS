#!/usr/bin/env bash
# Serve SAM 3.1 for runtime perception (GPU required). This is the one model
# that runs locally; the reasoner/Examiner/Judge are an API. See
# serving/sam/README.md for the one-time env setup. Run from the repo root in
# the `worlds-sam` env:
#
#   bash scripts/serve_sam.sh        # serves /segment + /segment_batch on :8772
#
# Then on the WORLDS host, point .env at it:
#   SAM_VIDEO_SERVER_URL=http://<this-host>:8772
# (SAM_SERVER_URL is reserved/inactive — no shipped code reads it.)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PORT="${SAM_PORT:-8772}"
export SAM_MODEL_ID="${SAM_MODEL_ID:-facebook/sam3.1}"
echo "Serving ${SAM_MODEL_ID} on :${PORT} (GET /health, POST /segment, POST /segment_batch)"
exec python -m uvicorn serving.sam.server:app --host 0.0.0.0 --port "${PORT}"
