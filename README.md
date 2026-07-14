# WORLDS

**Structured World-State Reasoning for Agentic Robotic Search** (CoRL 2026).

<p align="center">
  <img src="assets/hero.png" alt="WORLDS overview: an operator task and multimodal evidence ground a Structured World State; Reasoners compile hypotheses, questions, and viewpoints into one sensing tour; perception answers the questions; a Judge commits the target." width="100%">
</p>
<p align="center"><em>An operator task and a multimodal evidence stream ground a Structured World State (prior OSM footprints plus runtime perception). Each turn, Reasoners compile these into grounded hypotheses, visual questions, and viewpoint requests; a planner merges them into one sensing tour, perception answers the questions, and a Judge commits the target — here, a maintenance building absent from the prior map.</em></p>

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

The thorough system reference lives in [`worlds/README.md`](worlds/README.md)
(rendered when you open the [`worlds/`](worlds/) package): the component layout,
the per-episode pipeline, the paper-concept → code map, the terminology bridge,
configuration, and the workdir handoff.

## Repository map

| Directory | What it holds |
| --- | --- |
| `worlds/README.md` | The thorough architecture reference (component layout, pipeline, paper → code map, config). |
| `worlds/sws/` | The Structured World State: graph model, OSM-prior seeding, runtime detection merge, geometry and spatial ops. See [architecture §3](worlds/README.md#3-paper-concept--code-map). |
| `worlds/perception/` | SAM 3 runtime adapter, the citynav_native nadir crop, geolocation, and the viewpoint picker (contract κ). See [architecture §2b](worlds/README.md#2b-compliant-parallel-sweep-phase-abcd). |
| `worlds/search/` | The reasoning engine: compiler, K Reasoners, Examiner, Judge, tour synthesis, and the read-only Find/Inspect tools. See [architecture §2a](worlds/README.md#2a-pre-flight-compile). |
| `worlds/llm/` | OpenAI-compatible LLM client, vision helpers, and Qwen tokenisation. |
| `worlds/bench/` | The CityNav adapter, per-episode runner, discrete-action flight model, metrics, and the `worlds-bench` CLI. See [architecture §2c](worlds/README.md#2c-compliant-replay--scoring). |
| `serving/sam/` | The SAM 3.1 HTTP service (its own env; see `serving/sam/README.md`). |
| `scripts/` | `fetch_upstream.sh`, `bake_data.sh`, `serve_sam.sh`. |
| `configs/citynav.yaml` | The exact benchmark configuration behind the 45.28% number. |
| `third_party/citynav` | The upstream **CityNav** benchmark (Lee et al., 2024), pinned as a git submodule. Its `gsamllavanav` package holds the dataset's observation renderer and map geometry; WORLDS imports only the byte-faithful nadir crop and ground-level tables from it so evaluation matches the official protocol. See [`third_party/README.md`](third_party/README.md) and the patch inventory in [`VENDOR.md`](worlds/perception/citynav_native/VENDOR.md). |

## Requirements

Running the benchmark needs three things. Where each one runs is up to you — one
machine or several (detailed in [architecture §1](worlds/README.md#1-components-and-hosts)):

* **An LLM inference endpoint** driving the Reasoners, Examiner, and Judge — any
  OpenAI-compatible API. Use a hosted provider with an API key, or self-serve the
  weights with vLLM. This is the only piece you strictly need an account or a key
  for.
* **A SAM 3.1 segmentation server** for runtime perception. This is the one
  component that wants a GPU; start it with `scripts/serve_sam.sh` and point
  `SAM_VIDEO_SERVER_URL` at it.
* **The `worlds-bench` process** itself, which runs the episode loop, the SWS
  graph, and the agent orchestration over those two endpoints. It loads no model
  in-process, so it is light on compute and has no special host requirement — run
  it wherever is convenient, including the same box as the SAM server. The SWS
  mask ops use numpy by default; `pip install -e '.[gpu]'` adds optional cupy
  acceleration when a GPU is present.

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
[architecture §5](worlds/README.md#5-configuration) for the full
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
value is `spl_pos` (see [architecture §2c](worlds/README.md#2c-compliant-replay--scoring)).

## Glossary

Paper terms, reconciled with the code once here; the full terminology bridge is
[architecture §4](worlds/README.md#4-terminology-bridge).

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
