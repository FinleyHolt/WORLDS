# SAM 3.1 serving

WORLDS runtime perception calls a SAM 3.1 HTTP endpoint (`/segment`). SAM 3.1
needs a GPU, so it runs as a small separate service — the only model that runs
locally (the reasoner / Examiner / Judge are an API). A CPU-only WORLDS host
just points `SAM_SERVER_URL` / `SAM_VIDEO_SERVER_URL` at this box.

## One-time setup (GPU box)

```bash
micromamba create -f serving/sam/environment.yml
micromamba activate worlds-sam

# FAIR SAM 3 package (not on conda/pip indexes):
pip install "git+https://github.com/facebookresearch/sam3.git"

# facebook/sam3.1 weights are gated — authenticate once:
hf auth login            # or: export HF_TOKEN=...
pip install -e .         # so `serving.sam.server` is importable, or run from repo root
```

## Serve

```bash
bash scripts/serve_sam.sh        # GET /health, POST /segment[_batch] on :8772
```

Then on the WORLDS host set both URLs in `.env`:
`SAM_SERVER_URL=http://<this-host>:8772` and
`SAM_VIDEO_SERVER_URL=http://<this-host>:8772`.

## Files

- `server.py` — FastAPI server (`/health`, `/segment`, `/segment_batch`).
- `sam3_1_engine.py` — loads `facebook/sam3.1` (override with `SAM_MODEL_ID`) via
  the FAIR `sam3` package and runs stateless image segmentation.
- `serve_request_metrics.py` — request timing for `/metrics` (optional).

The client contract this serves is in `worlds/perception/sam3_1_client.py` and
`worlds/perception/sam3_1_video_adapter.py`.
