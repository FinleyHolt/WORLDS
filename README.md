# WORLDS

Structured World-State Reasoning for Agentic Robotic Search. This repo runs the
CityNav benchmark and reproduces the paper result: **45.28% SR** on
`test_unseen` (all 5,311 episodes).

A team of reasoners ground an instruction against a Structured World State (a
graph seeded from OpenStreetMap priors and updated by SAM 3 runtime perception),
propose competing hypotheses and the views that would confirm them, a planner
merges those into one sensing tour, a multimodal Examiner grades each view, and
a Judge commits the target.

## Install

One environment runs the bake + eval workflow (the one exception: bake
step 1 rasterizes point clouds with PDAL, which is conda-forge-only and
lives in its own small env — see Data below):

```bash
git clone --recursive git@github.com:FinleyHolt/WORLDS.git && cd WORLDS
# (--recursive pulls the pinned upstream CityNav code, third_party/citynav)
micromamba create -f environment.yml      # or: conda env create -f environment.yml
micromamba activate worlds
pip install -e . --no-deps                # installs the `worlds-bench` CLI
```

CPU-only host. The reasoner/Examiner/Judge run through an OpenAI-compatible API
and SAM 3 perception behind an HTTP endpoint — no models load locally. The
world-state mask ops fall back to numpy on CPU; for GPU acceleration add cupy
(`micromamba install -c conda-forge cupy`).

## Configure

```bash
cp .env.example .env     # then edit
```

- `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` — OpenAI-compatible endpoint.
  Reproducing 45.28% needs **Qwen3.6-35B-A3B** (vision-capable) as the model;
  default points at it via OpenRouter. Any OpenAI-compatible vision endpoint
  runs, but only this model reproduces the number.
- `SAM_SERVER_URL` / `SAM_VIDEO_SERVER_URL` — a SAM 3.1 (`facebook/sam3.1`)
  HTTP endpoint (both usually point at the same server; the runtime
  per-frame adapter reads `SAM_VIDEO_SERVER_URL`). SAM needs a GPU, so it
  runs as a small separate service: set it up once on a GPU box per
  `serving/sam/README.md` (`scripts/serve_sam.sh`), then point these at it.
  A CPU-only WORLDS host just needs the URLs.
- `CITYNAV_ROOT` — where the data lives (below).

## Data (one-time)

No data is redistributed; fetch upstream and bake locally:

```bash
scripts/fetch_upstream.sh    # CityNav splits + CityRefer objects + SensatUrban
# bake step 1 runs upstream's exact PDAL/GDAL rasterizer; PDAL is
# conda-forge-only, so give the rasterize step its own env once:
micromamba create -n rasterize -c conda-forge pdal python=3.10
micromamba run -n rasterize pip install rasterio pillow
RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
```

## Run

```bash
worlds-bench --split test_unseen --limit 1               # smoke test (1 episode, serial)
worlds-bench --split test_unseen --sample 300 --workers 8 # representative subset, parallel
worlds-bench --split test_unseen --workers 8             # full 5,311 episodes
```

`--workers K` fans episodes across K worker processes sharing the LLM + SAM
endpoints (each episode is CPU + HTTP only, so there is no GPU contention on the
WORLDS host); throughput is bounded by the LLM endpoint. Without it the run is
serial. `--sample N` runs N evenly-spaced episodes (representative across all
maps); `--limit N` takes the first N.

Writes `output/citynav/{predictions.jsonl,summary.json}` and prints SR / NE / OSR.

## Layout

```
worlds/
  llm/          OpenAI-compatible client + vision helpers + qwen3 sampling
  sws/          Structured World State: graph build, runtime upsert, I/O
  perception/   SAM 3.1 client, CityNav observation crop, orthographic viewpoints
  search/       the reasoning engine: compiler, reasoners, Examiner, Judge, tour synth
  bench/        CityNav adapter, metrics, the per-episode runner, and `worlds-bench`
  drone_utils/  CUDA OOM classification for compile fault attribution
serving/sam/    the SAM 3.1 HTTP service (own env; see serving/sam/README.md)
scripts/        fetch_upstream.sh, bake_data.sh, serve_sam.sh
third_party/citynav    upstream benchmark code, pinned submodule (observation + rasterizer)
configs/citynav.yaml   the exact 45.28% run configuration
```
