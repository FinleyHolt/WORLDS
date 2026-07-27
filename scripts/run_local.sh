#!/usr/bin/env bash
# Reproduce WORLDS on a single GPU box with one command: bring up the SAM 3.1
# server locally, run the benchmark against it, and tear the server down on exit.
# All arguments are passed through to `worlds-bench`:
#
#   scripts/run_local.sh --split test_unseen --limit 1
#   scripts/run_local.sh --split test_unseen --workers 8
#
# Assumes two environments on this box (created per the READMEs): the `worlds`
# env (this repo) and the `worlds-sam` env (serving/sam). A third env,
# `rasterize`, is needed only to bake the data (scripts/bake_data.sh), not to
# run. Override the names or the runner if yours differ:
#
#   ENV_RUN   how to run a command in a named env   (default: "micromamba run -n")
#   WORLDS_ENV / SAM_ENV                              (default: worlds / worlds-sam)
#   SAM_PORT                                          (default: 8772)
#   SAM_STARTUP_TIMEOUT  seconds to wait for weights  (default: 300)
#
# If SAM_VIDEO_SERVER_URL already points at a healthy server (yours, or one on
# another box), this script reuses it and skips the local launch: that is the
# bring-your-own-server / multi-box path.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ENV_RUN="${ENV_RUN:-micromamba run -n}"
WORLDS_ENV="${WORLDS_ENV:-worlds}"
SAM_ENV="${SAM_ENV:-worlds-sam}"
SAM_PORT="${SAM_PORT:-8772}"
SAM_STARTUP_TIMEOUT="${SAM_STARTUP_TIMEOUT:-300}"
# .env supplies the LLM endpoint and data root; the bench loads it too, but we
# read it here for the pre-flight checks. Source it BEFORE deriving SAM_URL so a
# SAM_VIDEO_SERVER_URL (or SAM_PORT) set only in .env (the documented home for
# it) is honored. `set -a` lets .env populate vars that are unset in the shell,
# while a shell-exported override still wins.
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# Honor a caller-supplied SAM_VIDEO_SERVER_URL (yours, or one on another box);
# otherwise default to a local server on SAM_PORT. We only launch/tear down a
# local server when SAM_URL is that localhost default; a remote URL is reused
# as-is and never triggers a local GPU launch. Re-derive here (after .env) so
# values supplied via .env are reflected.
SAM_PORT="${SAM_PORT:-8772}"
SAM_LOCAL_URL="http://127.0.0.1:${SAM_PORT}"
SAM_URL="${SAM_VIDEO_SERVER_URL:-${SAM_LOCAL_URL}}"

# --- Pre-flight: catch the failures that otherwise surface minutes in ----------
if [ ! -f .env ]; then
  echo "ERROR: no .env; copy .env.example to .env and set your LLM endpoint." >&2
  exit 1
fi
TILES_DIR="${SEARCH_CITYNAV_TILES:-tiles/citynav_2m}"
if ! ls "${TILES_DIR}"/*_graph.npz >/dev/null 2>&1; then
  echo "ERROR: no baked tiles under ${TILES_DIR}; run scripts/bake_data.sh first." >&2
  echo "       (override the location with SEARCH_CITYNAV_TILES.)" >&2
  exit 1
fi
if [ -n "${LLM_BASE_URL:-}" ]; then
  if ! curl -sf -m 10 -H "Authorization: Bearer ${LLM_API_KEY:-}" \
       "${LLM_BASE_URL%/}/models" >/dev/null 2>&1; then
    echo "WARNING: ${LLM_BASE_URL%/}/models did not answer; if your endpoint is up"
    echo "         and just lacks /models, ignore this; otherwise start it first."
  fi
fi

sam_healthy() { curl -sf -m 5 "${SAM_URL}/health" >/dev/null 2>&1; }

# --- SAM: reuse an existing server, or launch one locally ----------------------
SAM_PID=""
cleanup() {
  if [ -n "${SAM_PID}" ] && kill -0 "${SAM_PID}" 2>/dev/null; then
    echo "Stopping local SAM server (pid ${SAM_PID})."
    kill "${SAM_PID}" 2>/dev/null || true
    wait "${SAM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if sam_healthy; then
  echo "Reusing SAM server already healthy at ${SAM_URL}."
elif [ "${SAM_URL}" != "${SAM_LOCAL_URL}" ]; then
  # A remote SAM_VIDEO_SERVER_URL was supplied but is not answering. Do NOT fall
  # back to a local GPU launch; that would defeat the multi-box split.
  echo "ERROR: SAM server at ${SAM_URL} (from SAM_VIDEO_SERVER_URL) is not healthy." >&2
  echo "       Start it there, or unset SAM_VIDEO_SERVER_URL to launch one locally." >&2
  exit 1
else
  SAM_LOG="$(mktemp -t worlds-sam.XXXXXX.log)"
  echo "Starting SAM 3.1 server in env '${SAM_ENV}' on ${SAM_URL} (log: ${SAM_LOG})."
  SAM_PORT="${SAM_PORT}" ${ENV_RUN} "${SAM_ENV}" bash scripts/serve_sam.sh \
    >"${SAM_LOG}" 2>&1 &
  SAM_PID=$!
  deadline=$(( SECONDS + SAM_STARTUP_TIMEOUT ))
  until sam_healthy; do
    if ! kill -0 "${SAM_PID}" 2>/dev/null; then
      echo "ERROR: SAM server exited during startup. Last log lines:" >&2
      tail -n 25 "${SAM_LOG}" >&2
      exit 1
    fi
    if [ "${SECONDS}" -ge "${deadline}" ]; then
      echo "ERROR: SAM server not healthy after ${SAM_STARTUP_TIMEOUT}s. Last log lines:" >&2
      tail -n 25 "${SAM_LOG}" >&2
      exit 1
    fi
    sleep 3
  done
  echo "SAM server healthy."
fi

# --- Run the benchmark ---------------------------------------------------------
echo "Running: worlds-bench $*"
SAM_VIDEO_SERVER_URL="${SAM_URL}" ${ENV_RUN} "${WORLDS_ENV}" worlds-bench "$@"
