# WORLDS

**Structured World-State Reasoning for Agentic Robotic Search** (CoRL 2026).

WORLDS grounds a natural-language search instruction against a **Structured
World State (SWS)** — an object graph seeded from OpenStreetMap priors and
updated by SAM 3 runtime perception. **K parallel Reasoners** each interpret the
instruction, ground it against the SWS, and commit a hypothesis with the views
that would confirm it; a deterministic stage compiles those into one sensing
tour; a multimodal **Examiner** verifies each (object, predicate) per view; and
a **Judge** commits the target.

On CityNav `test_unseen` — **all 5,311 episodes** — WORLDS reaches **SR 45.28%**
(prior best ViSA 36.11%); the OpenStreetMap prior alone, with no runtime
perception, already reaches **44.1%**.

The full system reference lives in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): the two-host split, the
per-episode pipeline, the paper-concept → code map, the terminology bridge,
configuration, and the workdir handoff.

## Repository map

| Directory | What it holds |
| --- | --- |
| `worlds/sws/` | The Structured World State: graph model, OSM-prior seeding, runtime detection merge, geometry and spatial ops. See [ARCHITECTURE §3](docs/ARCHITECTURE.md#3-paper-concept--code-map). |
| `worlds/perception/` | SAM 3 runtime adapter, the citynav_native nadir crop, geolocation, and the viewpoint picker (contract κ). See [ARCHITECTURE §2b](docs/ARCHITECTURE.md#2b-compliant-parallel-sweep-phase-abcd). |
| `worlds/search/` | The reasoning engine: compiler, K Reasoners, Examiner, Judge, tour synthesis, and the read-only Find/Inspect tools. See [ARCHITECTURE §2a](docs/ARCHITECTURE.md#2a-pre-flight-compile). |
| `worlds/llm/` | OpenAI-compatible LLM client, vision helpers, and Qwen tokenisation. |
| `worlds/bench/` | The CityNav adapter, per-episode runner, discrete-action flight model, metrics, and the `worlds-bench` CLI. See [ARCHITECTURE §2c](docs/ARCHITECTURE.md#2c-compliant-replay--scoring). |
| `worlds/drone_utils/` | CUDA OOM classification that turns a mid-compile OOM into a clean episode abort. |
| `serving/sam/` | The SAM 3.1 HTTP service (its own env; see `serving/sam/README.md`). |
| `scripts/` | `fetch_upstream.sh`, `bake_data.sh`, `serve_sam.sh`. |
| `configs/citynav.yaml` | The exact benchmark configuration behind the 45.28% number. |
| `third_party/citynav` | Pinned CityNav submodule (observation + rasterizer). The submodule URL is a pin-availability fork of [`water-cookie/citynav`](https://github.com/water-cookie/citynav) carrying a small, enumerated set of path/rasterizer patches; the byte-faithful observation code (`cropclient.py`) is verified untouched. See [`VENDOR.md`](worlds/perception/citynav_native/VENDOR.md). |

## Requirements

WORLDS runs on **two hosts** (detailed in
[ARCHITECTURE §1](docs/ARCHITECTURE.md#1-the-two-hosts)):

* **The WORLDS host is CPU-only.** The episode loop, the SWS graph, the
  Reasoners, the Examiner, and the Judge are all CPU + HTTP. No model loads
  locally. (The SWS mask ops fall back to numpy on CPU; `pip install -e '.[gpu]'`
  adds optional cupy acceleration.)
* **SAM serving REQUIRES a GPU.** Run the SAM service on a GPU box and point
  `SAM_VIDEO_SERVER_URL` at it.
* **Any OpenAI-compatible LLM endpoint** — a hosted provider or a self-served
  vLLM deployment.

## Install

```bash
git clone --recursive https://github.com/FinleyHolt/WORLDS.git && cd WORLDS
# --recursive pulls the pinned CityNav submodule (third_party/citynav); it is a
# pin-availability fork of water-cookie/citynav — see worlds/perception/citynav_native/VENDOR.md
micromamba create -f environment.yml      # or: conda env create -f environment.yml
micromamba activate worlds
pip install -e . --no-deps                # installs the `worlds-bench` CLI
```

Transcript compaction is a no-op without the tokenizer extra
(`pip install -e '.[tokenizer]'`); it does not affect the benchmark number.

## Configure

```bash
cp .env.example .env     # then edit
```

* `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` — the OpenAI-compatible LLM
  endpoint driving the Reasoners, Examiner, and Judge. `LLM_API_KEY` is
  **required** for hosted endpoints; leave it blank only for a keyless
  self-hosted vLLM deployment. The default points at **Qwen3.6-35B-A3B**, the
  model that reproduces 45.28%.
* `SAM_VIDEO_SERVER_URL` — a `facebook/sam3.1` HTTP endpoint. The runtime
  per-frame adapter (`worlds/perception/sam3_1_video_adapter.py`) is the only
  code that reads a SAM URL from the environment. Stand it up per
  `serving/sam/README.md`. `SAM_SERVER_URL` is **reserved / inactive**: the
  compiler's still-image SAM path is an unwired stub on the citynav benchmark,
  so nothing reads that variable today; set only `SAM_VIDEO_SERVER_URL`.
* `CITYNAV_ROOT` — where the fetched + baked data lives (below). The bake
  scripts read it from the **shell environment only** (they do not source
  `.env`), so if you set a non-default value in `.env` you must also export it
  into your shell before running the Data step below — otherwise the scripts
  scaffold/bake to the default `~/datasets/citynav` while the runner reads your
  `.env` path and fails with "CityNav data not found".

`configs/citynav.yaml` is the exact benchmark config; many of its keys export to
env vars at config load, so shell / `.env` overrides win. See
[ARCHITECTURE §5](docs/ARCHITECTURE.md#5-configuration) for the full
YAML → env var mapping and the frozen numbers.

## Data (one-time)

Nothing is redistributed here. Three upstream datasets are downloaded
**manually** (SensatUrban is registration-gated).
`scripts/fetch_upstream.sh` scaffolds `$CITYNAV_ROOT` and prints the placement
manifest; put each source where the manifest says (the exact layout is read by
`worlds/bench/paths.py`). The bake scripts read `CITYNAV_ROOT` from the shell,
not `.env`, so export it first if you changed it from the default:

```bash
set -a; source .env; set +a    # or: export CITYNAV_ROOT=/your/path
```

| Source | Where to get it | Destination under `$CITYNAV_ROOT` |
| --- | --- | --- |
| CityNav splits + protocol (Lee et al., arXiv:2406.14240) | https://github.com/water-cookie/citynav | `data/citynav/citynav_*.json` |
| CityRefer `objects.json` | https://github.com/ATR-DBI/CityRefer | `data/cityrefer/objects.json` |
| SensatUrban block PLYs (registration-gated) | https://github.com/QingyongHu/SensatUrban | `raw_ply/{train,test}/*.ply` |

Then bake:

```bash
scripts/fetch_upstream.sh    # scaffolds $CITYNAV_ROOT + prints the manifest
# bake step 1 rasterizes the SensatUrban PLYs with upstream's exact PDAL/GDAL
# pipeline; PDAL is conda-forge-only, so it runs in its own env, pointed at by
# RASTERIZE_ENV (see scripts/bake_data.sh):
micromamba create -n rasterize -c conda-forge pdal python=3.10
micromamba run -n rasterize pip install rasterio pillow
RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
```

`bake_data.sh` produces the nadir RGBD rasters, the CityRefer feature tiles, and
the SWS graphs.

## Run

```bash
worlds-bench --split test_unseen --limit 1                # single-episode end-to-end check
worlds-bench --split test_unseen --sample 300 --workers 8 # representative subset, parallel
worlds-bench --split test_unseen --workers 8              # full 5,311 episodes
```

`--limit 1` runs one episode end-to-end. It exercises the real pipeline — there
is no mock mode — so it needs **live LLM + SAM endpoints and baked data**.
`--sample N` runs N evenly-spaced episodes (representative across all maps);
`--limit N` takes the first N; `--workers K` fans episodes across K worker
processes sharing the LLM + SAM endpoints (each episode is CPU + HTTP, so there
is no GPU contention on the WORLDS host).

Each run writes `output/citynav/predictions.jsonl` and
`output/citynav/summary.json`, and prints the split metrics (SR / NE / OSR, and
the Anderson SPL under `spl_pos`). The canonical `SPL` key is `null` in every
record — upstream ships no SPL — so it is not printed; the paper-comparable SPL
value is `spl_pos` (see [ARCHITECTURE §2c](docs/ARCHITECTURE.md#2c-compliant-replay--scoring)).

## Glossary

Paper terms, reconciled with the code once here; the full terminology bridge is
[ARCHITECTURE §4](docs/ARCHITECTURE.md#4-terminology-bridge).

| Term | Meaning |
| --- | --- |
| Structured World State (SWS) | The object graph `G=(O,E)` — nodes seeded from OSM priors and added by runtime detection, edges `contains` / `overlaps` / `adjacent`. |
| Reasoner (actor) | One of the K parallel agents that runs Interpret-Ground-Ask to ground the instruction against the SWS. |
| Examiner (verifier) | The multimodal per-leaf checker: verifies each (object, predicate) once → Pass / Fail / Unknown + confidence. |
| Judge (adjudicator) | Commits the final target at tour end (`SubmitFinalTarget`) or requests a second pass (≤ 2 extensions). |
| Question forest | A Reasoner's committed hypothesis structure: leaf / And / Or / WeightedAnd nodes over (referent, predicate) leaves. |
| Provenance | A node's origin tag: `prior` (OSM), `prior-confirmed`, or `runtime` (runtime SAM detection, named `detected_<N>`). |
| Sensing tour | The ordered stop list synthesised pre-flight — set-cover selection, open-path TSP ordering. |
| Contract (κ) | The CityNav sensing/navigation contract: 6 discrete actions, ~100-step budget, that viewpoint resolution respects. |
| SAM 3 / SAM 3.1 | The paper reports on the **SAM 3** family; the shipped checkpoint is **`facebook/sam3.1`**. Prose says SAM 3; every artifact (model id, weights repo, env var, engine file) says SAM 3.1. |
| Qwen model spellings | Three legitimate spellings, one per place: `Qwen3.6-35B-A3B` in prose; `qwen/qwen3.6-35b-a3b` as the `LLM_MODEL` wire id (OpenRouter); `qwen36-35b-a3b` as the yaml `llm_model` and self-host served-model-name. |

## Citation

Cite WORLDS via [`CITATION.cff`](CITATION.cff), and cite the CityNav benchmark
it evaluates on: *CityNav: Language-Goal Aerial Navigation Dataset with
Geographic Information* (Lee et al., [arXiv:2406.14240](https://arxiv.org/abs/2406.14240)).
