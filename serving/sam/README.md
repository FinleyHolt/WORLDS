# SAM 3.1 serving

WORLDS runtime perception calls a SAM 3.1 HTTP endpoint (`/segment`). SAM 3.1
needs a GPU, so it runs as a small separate service, the only model WORLDS runs
itself (the Reasoner / Examiner / Judge are reached over an LLM API). The
`worlds-bench` process points `SAM_VIDEO_SERVER_URL` at this box, wherever each
runs.

## One-time setup (GPU box)

```bash
micromamba create -y -f serving/sam/environment.yml
micromamba activate worlds-sam

# FAIR SAM 3 package (not on conda/pip indexes) (it serves the
# facebook/sam3.1 checkpoint):
pip install "git+https://github.com/facebookresearch/sam3.git"

# facebook/sam3.1 weights are gated; authenticate once:
hf auth login            # or: export HF_TOKEN=...
```

That is the whole install. `sam3` does not declare its runtime dependencies, so
`serving/sam/environment.yml` carries them (`setuptools<81` for `pkg_resources`,
`einops`, `pycocotools`, `psutil`); if the server still reports a missing module,
that is a gap in the yml rather than a step you are expected to fix by hand.

No `pip install` of the `worlds` package is needed here: the server is always
launched from the repo root (`scripts/serve_sam.sh` cd's there), so
`serving.sam.server` imports off the current directory. Keeping the `worlds`
package out of this env is deliberate: it keeps the GPU box lean (no rasterio /
ortools / opencv / shapely), matching `serving/sam/environment.yml`.

## Serve

```bash
bash scripts/serve_sam.sh        # GET /health, POST /segment[_batch] on :8772
```

Then on the WORLDS host set the URL in `.env`:
`SAM_VIDEO_SERVER_URL=http://<this-host>:8772` (the only SAM URL the runtime
reads; `SAM_SERVER_URL` is reserved/inactive).

## Files

- `server.py`: FastAPI server (`/health`, `/segment`, `/segment_batch`).
- `sam3_1_engine.py`: pulls the `facebook/sam3.1` checkpoint from the Hub
  (`download_ckpt_from_hf`; override with a local `SAM3_CHECKPOINT` /
  `SAM_CHECKPOINT` path) via the FAIR `sam3` package and runs stateless image
  segmentation.
- `serve_request_metrics.py`: request timing for `/metrics` (optional).

The `/health` endpoint reports `SAM_MODEL_ID` (default `facebook/sam3.1`) as its
`model_id` label.

The client contract this serves is in
`worlds/perception/sam3_1_video_adapter.py` (the runtime per-frame adapter that
POSTs to `/segment`).

See [`worlds/README.md`](../../worlds/README.md) for how `worlds-bench` consumes
this endpoint.
