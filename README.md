<h1 align="center">WORLDS</h1>

<p align="center">
  <b>Structured World-State Reasoning for Agentic Robotic Search</b><br>
  Finley R. Holt, Luis A. Pabon, John Irvin Alora, Jonas Frey, Marco Pavone<br>
  Stanford University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.23841"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2609.23841-b31b1b.svg"></a>
  <a href="https://worlds-search.github.io/"><img alt="Project page" src="https://img.shields.io/badge/project-page-2a7ab9.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/overview-dark.webp">
    <img src="assets/overview.webp" width="100%" alt="WORLDS overview. An OpenStreetMap prior seeds a Structured World State graph that runtime perception updates. Parallel Reasoners interpret the instruction, ground it as competing candidates, and ask predicate questions of specific graph objects. One shared sensing tour gathers the views; an Examiner grades each observation PASS, FAIL, or UNKNOWN; the Reasoners revise their rankings; a Judge selects the target or requests another pass.">
  </picture>
</p>

WORLDS (World-state Observation and Reasoning for Language-guided Discovery
and Search) turns a natural-language search instruction into a committed
target on a city-scale map. *"Find my red SUV. It's parked on the top deck of
the garage"*: the garage is on the map, the vehicle is not, and finding it
means flying to the garage and looking.

- A **Structured World State** holds the evidence: a persistent object graph
  seeded from OpenStreetMap and written at runtime only by perception, so a
  target absent from the map enters the graph once it is seen.
- **Parallel Reasoners** keep competing groundings of the instruction alive and
  attach yes/no questions to the graph objects that would separate them.
- **One shared sensing tour** serves every Reasoner's observations (an object
  and the questions asked of it): the minimum-length open path that covers
  them, with a greedy set cover when the solver finds no solution.
- A multimodal **Examiner** grades each question against each stop's marked
  frame, and a **Judge** commits a graph object or requests another pass.

The code map, from each paper concept to its module, is
[`worlds/README.md`](worlds/README.md).

No weights are trained on the benchmark. Every agent role runs one
frozen vision-language model
([Qwen3.8-Flash-Next](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4),
[Inkling-Small-NVFP4](https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4),
or [Gemma 4 26B-A4B](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4)),
and perception runs [SAM 3.1](https://huggingface.co/facebook/sam3.1).

## Results

CityNav `test_unseen`, scored on the drone's final pose against the target's
20 m region within a 200-action budget, as reported in the paper (arXiv v2,
Table I):

| Method | Episodes | SR (%) | OSR (%) | SPL |
| --- | ---: | ---: | ---: | ---: |
| *Published, each method's own inputs and budget* | | | | |
| GeoNav | | 25.9 | 41.6 | 0.160 |
| CLOSER-VLN | | 32.0 | 43.5 | 0.213 |
| SBFNav | | 32.3 | 46.0 | 0.304 |
| ViSA | | 36.1 | 43.4 | 0.273 |
| GeoReasoner | | 37.8 | 59.6 | 0.279 |
| **WORLDS (Qwen)** | 5,311 | **67.4** | **79.2** | **0.559** |
| **WORLDS (Inkling)** | 5,311 | 57.4 | 72.8 | 0.481 |
| **WORLDS (Gemma)** | 5,311 | 47.6 | 66.7 | 0.396 |
| *Shared episodes and inputs, Qwen* | | | | |
| **WORLDS (control)** | 1,000 | **67.7** | **79.3** | **0.555** |
| No Examiner | 1,000 | 64.7 | 76.2 | 0.538 |
| One Reasoner (K = 1) | 1,000 | 58.9 | 68.4 | 0.501 |
| ViSA-inspired (adapted) | 1,000 | 37.6 | 60.8 | 0.286 |
| GeoNav (adapted) | 1,000 | 28.1 | 66.2 | 0.174 |

WORLDS runs under an OSM-only prior and a high-resolution orthographic
observation, which differ from the published baselines' native protocols. The
lower block holds the model (Qwen), prior, observation backend, perception
model, executor, budget, and episode IDs fixed; both adapted baselines are in
[`baselines/`](baselines/README.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
    <img src="assets/results.png" width="100%" alt="Four panels, for Gemma, Inkling, and Qwen. (a) Success at one, two, four, and eight Reasoners on the shared 1,000 episodes: 58.9, 66.0, 66.8, and 69.4% with Qwen; 55.2, 59.7, 58.0, and 58.2% with Inkling; 45.4, 45.4, 48.0, and 47.1% with Gemma. (b) With and without the Examiner: 67.7 and 64.7% with Qwen, 57.3 and 58.7% with Inkling, 45.7 and 44.6% with Gemma. (c) On all 5,311 episodes, 100 and 200 actions: 64.1 and 67.4% with Qwen, 54.7 and 57.4% with Inkling, 45.2 and 47.6% with Gemma. (d) Success against generated tokens per episode: with each model, every WORLDS setting exceeds every baseline setting.">
  </picture>
</p>

Figure as reported in the paper (arXiv v2). With Inkling, going from one
Reasoner to eight requests 2.0× as many map objects at 0.32 additional sensing
stops. At reasoning effort 0.0, WORLDS with Inkling reaches 44.7% on 18.0k
generated tokens per episode, against 25.6% on 57.0k for adapted GeoNav at
effort 0.99.

### On a quadrotor

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/quadrotor-dark.webp">
    <img src="assets/quadrotor.webp" width="100%" alt="The recorded flight trajectory over an aerial basemap visits three generated sensing waypoints, with onboard frames of the parking lot, the pool, and the red SUV on the top deck of a parking garage, enlarged in a gold box.">
  </picture>
</p>

A PX4 quadrotor (Raspberry Pi 5, IMX290 camera) flew the three sensing
waypoints WORLDS compiled from an OSM-seeded map, arriving within 2.5 to 5.8 m
of each. An image-datalink failure kept the frames from reaching the agents in
flight; processing the recorded images after landing, WORLDS selected the
intended target in all three tasks: a parking lot grounded through its
relation to a named building, a pool selected despite a contradicting
directional cue, and a red SUV absent from the map that perception added to
the graph. The code that runs the method with the aircraft in the loop, and
replays the recorded sortie through it, is described in
[Flying the method](#flying-the-method).

## Repository layout

| Path | Contents |
| --- | --- |
| [`worlds/`](worlds/README.md) | The method: Structured World State, perception client, Reasoners, Examiner, Judge, tour synthesis, and the LLM client. It imports nothing from the harnesses. Its README maps the paper's concepts to code. |
| [`baselines/`](baselines/README.md) | The adapted GeoNav and ViSA-inspired policies, and every substitution each makes. |
| [`benchmarks/citynav/`](benchmarks/citynav/README.md) | The CityNav harness: the `worlds-bench` runner (`run/`), scoring, the bake, the row contract, run manifest, and offline readers. |
| `benchmarks/flight/` | The same engine flown by a vehicle: the mission harness, the stdio protocol a ground station drives, a kinematic twin, and the replay of a recorded sortie. |
| `configs/` | The control, `citynav.yaml`, which declares every key, each one required, and its ablations, the baselines and the Stanford flight, each an override whose `base:` names `citynav.yaml` and holds only the keys it changes; tests pin that. |
| [`tiles/`](tiles/README.md) | The OpenStreetMap prior; local bakes land beside it. |
| `scripts/` | Data scaffolding and the bake. |
| `third_party/citynav` | The upstream CityNav benchmark, pinned. |

`ruff check .` and `pytest` are the gate. `pytest` checks the shipped prior
without a bake: every feature OSM-sourced, no CityRefer field, counts matching
the tile metadata; it bakes two of its blocks on the CPU, checks that bake
against the prior, and flies one episode end to end on it with only the two
endpoints faked. With the full bake present, the bake checks run over every
block. The conventions the tree keeps and the choices every number stands on
are in [`worlds/README.md`](worlds/README.md#conventions-and-load-bearing-choices).

This repository is the paper's code, provided as is and not maintained.
Contact: Finley R. Holt, frholt@stanford.edu.

## Installation

```bash
git clone --recursive https://github.com/FinleyHolt/WORLDS.git && cd WORLDS
micromamba create -y -f environment.lock.yml && micromamba activate worlds
pip install -e . --no-deps --no-build-isolation   # the worlds-bench CLI
pip install --group test                         # pytest and ruff, for the gate
```

The install is editable, into the env made for it. The code finds
`configs/`, `tiles/` and `.env` relative to the repository root, and two of
its top-level packages, `baselines` and `benchmarks`, have names generic
enough to collide in a shared environment. `--no-deps --no-build-isolation`
builds with the lock's own setuptools and fetches nothing, so the env stays
exactly the lock's solve.

`environment.lock.yml` pins every package for linux-64, the pip-installed
ones included; `environment.yml` states the same packages as ranges, for a
fresh solve. Both are for Linux x86-64.

The benchmark flies its episodes on the CPU, as a client of two HTTP
endpoints that you provide (next section); this repository ships no model
serving.

## Endpoints

Copy `.env.example` to `.env` and point it at both.

**Reasoning: an OpenAI-style chat endpoint** (`SEARCH_REASONER_URL`, one
URL, and `LLM_API_KEY`). The Reasoners, Examiner, and Judge post to
`/v1/chat/completions` with fields beyond OpenAI's, and discovery reads the
served model, its context window and its tokenizer at startup. It also
sends one strict `json_schema` request at reasoning effort 0.99 and refuses
a serve whose answer carries no reasoning (in `reasoning_content`,
`reasoning`, or a think block leading the content) or whose content is not
the schema's object, since Interpret, Ask, the Examiner's verdict and the
Judge would then answer without reasoning. It sends the request again at
effort `none` and refuses a serve that still reasons: that serve ignores
the per-request effort, which the effort sweep and compaction set (SGLang
0.5.18 with `--reasoning-parser inkling` passes both).
[`worlds/llm/README.md`](worlds/llm/README.md#what-the-endpoint-must-accept)
states what the endpoint must accept, and when to pin the model with
`SEARCH_ENDPOINT_SPEC_OVERRIDE` or name its tokenizer with
`SEARCH_COMPACT_TOKENIZER_NAME`. Every config names its reasoning effort,
sent on every Reasoner, Examiner, and Judge call;
`SEARCH_SAMPLING_REASONING_EFFORT` overrides it.

The release carries a model card ([`worlds/llm/model_card.py`](worlds/llm/model_card.py))
for each of three served ids, and discovery refuses any other:

| Served id | Tokenizer | Sampling besides temperature | Reasoning effort, thinking on | Thinking off |
| --- | --- | --- | --- | --- |
| `inkling-small` (the paper's, below) | `thinkingmachines/Inkling-Small-NVFP4` | top-p 0.95, top-k 64 | a number in [0, 0.99] or a named rung | `reasoning_effort: "none"` |
| `qwen38-flash-next-nvfp4` (Qwen3.8-Flash-Next) | `RadixArk/Qwen3.8-Flash-Next-NVFP4` | top-p 0.95, top-k 20 (its `generation_config.json`) | `low`, `medium` or `xhigh` | `enable_thinking: false`, no effort |
| `gemma4-26b-a4b-nvfp4` (Gemma 4 26B-A4B) | `nvidia/Gemma-4-26B-A4B-NVFP4` | top-p 0.95, top-k 64 (its `generation_config.json`); presence penalty 0.5, the best success rate of a sweep over 0.25-1.5 on CityNav `train_seen`, which about halves its repetition loops | `high` (its template reads no effort) | `enable_thinking: false`, no effort |

Neither template takes the configs' 0.99. Qwen3.8-Flash-Next's arms run
with `SEARCH_SAMPLING_REASONING_EFFORT=xhigh` against SGLang 0.5.20 with
`--served-model-name qwen38-flash-next-nvfp4`, `--reasoning-parser qwen3`
and `--tool-call-parser qwen3_coder`. Gemma 4 26B-A4B's arms run with
`SEARCH_SAMPLING_REASONING_EFFORT=high` against SGLang with
`--served-model-name gemma4-26b-a4b-nvfp4`, `--reasoning-parser gemma4` and
`--tool-call-parser gemma4`.

The release's settings:

| Setting | Value |
| --- | --- |
| Model | `thinkingmachines/Inkling-Small-NVFP4` (276B total, 12B active), served as `inkling-small` |
| Context | 262,144 tokens. Reasoner, Examiner, and Judge requests send no `max_tokens`, so the serve bounds an answer (at most the window less the prompt). The baselines cap a reasoning call at 40,000 (`baselines/seam.py::FREE_CALL_MAX_TOKENS`); compaction calls cap at 2,048 |
| Sampling | temperature 1.0, passed where each call is built ([`worlds/llm/sampling.py`](worlds/llm/sampling.py)`::thinking_sampling_kwargs`; 0.6 for the ViSA-inspired baseline, `baselines/seam.py`); top-p 0.95 and top-k 64 ([`worlds/llm/model_card.py`](worlds/llm/model_card.py)); no presence penalty |
| Reasoning effort | 0.99 on every Reasoner, Examiner, and Judge call; context compaction always sends `none` (thinking off), at every effort setting |
| Serving | SGLang 0.5.18 with the Inkling reasoning and tool-call parsers, one replica per B300 GPU |

**Serve used for the paper.** Stock SGLang 0.5.18, unpatched, one worker
per GPU, launched with the Inkling card's flags:

```bash
SGLANG_ENABLE_UNIFIED_RADIX_TREE=1 python -m sglang.launch_server \
  --model-path <Inkling-Small-NVFP4> --tp-size 1 --context-length 262144 \
  --served-model-name inkling-small --mem-fraction-static 0.85 \
  --tool-call-parser inkling --reasoning-parser inkling --quantization modelopt_fp4 \
  --attention-backend fa4 --page-size 128 --fp4-gemm-backend flashinfer_trtllm \
  --moe-runner-backend flashinfer_trtllm_routed --mamba-radix-cache-strategy extra_buffer \
  --swa-full-tokens-ratio 0.1 --mamba-full-memory-ratio 0.1 --enable-multimodal \
  --enable-metrics --enable-cache-report --trust-remote-code
```

The FP4 GEMM and MoE backends are named explicitly; `auto` is not the
same serve. The workers sit behind sglang-router with `--policy cache_aware`
and `--request-timeout-secs 3600`, started once every worker answers
`/health`. The router's `/v1/models` reports no context window, so behind
it set `SEARCH_ENDPOINT_SPEC_OVERRIDE=inkling-small:262144`. On the SAM
server, keep a request's queue wait below the client's 120 s read timeout.

**Perception: a SAM 3.1 segmentation endpoint** (`SAM_SERVER_URL`, one URL
per replica, comma-separated). Any server that speaks the `/health` and
`/segment` contract in
[`worlds/perception/README.md`](worlds/perception/README.md#the-segmentation-endpoint)
works; that section also says how the client picks a replica and what it
retries. The `facebook/sam3.1` weights are gated on Hugging Face: request
access before downloading them. The paper's server ran that image model with
every concept as one batched query at 1008 px, keeping masks with score ≥ 0.3
and area ≥ 32 px, ordered by concept then descending score.

## Reproducing the CityNav results

**1. Data.** Nothing downloads automatically. `scripts/fetch_upstream.sh`
creates `$CITYNAV_ROOT`, prints where each source goes (the CityNav episode
splits, whose rows carry each target, and the SensatUrban point clouds), and
checks the `test_unseen` split against the sha256 the paper's runs read.
SensatUrban access is granted by request form, so submit that first.

**2. Bake.** The OpenStreetMap prior the paper flew ships in
[`tiles/citynav_2m_osmv3/`](tiles/README.md): 8,450 OSM objects over 34
blocks. The bake rasterizes the point clouds into the 0.1 m/px orthophoto
(step 1, in the `rasterize` env) and groups the prior's rows per block
(step 2), from which each episode builds its Structured World State graph:

```bash
micromamba create -y -f scripts/rasterize.lock.yml
RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
```

**3. Check.** Probe the config, the bake, the split file, the episode
selection, every SAM replica, and the reasoning endpoint once:

```bash
worlds-bench --check
```

It prints the served model, its context window, and its tokenizer, and fails
if the episode split is not the paper's. Given the run's own arguments and an
`--out-dir` that already holds a run, it also compares them to that run's
manifest and names each key a resume would be refused for.

**4. Run.** Each row of the paper's tables is one config over one episode
selection. The shared 1,000 episodes are the 1,000 after the first 2,656 of a
seed-1234 shuffle of `test_unseen`:

```bash
worlds-bench --workers 32 --out-dir output/full          # all 5,311 episodes

SHARED=(--sample-seed 1234 --sample-offset 2656 --limit 1000)
worlds-bench --workers 32 "${SHARED[@]}" --config configs/abl/no_examiner.yaml --out-dir output/no_examiner
for k in 1 2 4 8; do
  worlds-bench --workers 32 "${SHARED[@]}" --config configs/abl/reasoners_$k.yaml --out-dir output/reasoners_$k
done
worlds-bench --workers 32 "${SHARED[@]}" --config configs/baseline_visa.yaml   --out-dir output/visa
worlds-bench --workers 32 "${SHARED[@]}" --config configs/baseline_geonav.yaml --out-dir output/geonav

# the reasoning-effort sweep (Fig. 3d): every harness at each setting
for e in 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
  for h in worlds:citynav visa:baseline_visa geonav:baseline_geonav; do
    SEARCH_SAMPLING_REASONING_EFFORT=$e worlds-bench --workers 32 "${SHARED[@]}" \
      --config configs/${h#*:}.yaml --out-dir output/effort/${h%%:*}_$e
  done
done
```

The control on the shared 1,000 is the full run read over those episodes, not
a separate run.

**5. Read.** Every run root holds `episodes.jsonl`, one directory per attempt,
and `run_manifest.json`, the run's identity
([what it records](benchmarks/citynav/analysis/README.md#provenance)):

```bash
python -m benchmarks.citynav.analysis.run_report output/full
python -m benchmarks.citynav.analysis.ab_report output/full output/no_examiner
```

[`benchmarks/citynav/analysis/`](benchmarks/citynav/analysis/README.md) maps
every number in the paper to the reader and command that derive it.

### Compute and running a campaign

What each arm spent on the shared 1,000 episodes, as reported in the paper
for Inkling-Small (arXiv v2, Table II gives all three models; tokens are
per-episode means, requests per-episode medians, and worker hours the sum of
episode wall clocks under parallel serving):

| Arm | SR (%) | Input tokens (k) | Generated tokens (k) | Requests | Worker hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 57.3 | 2,036.2 | 159.6 | 129 | 343 |
| K = 1 | 55.2 | 801.3 | 69.1 | 55 | 303 |
| K = 2 | 59.7 | 1,260.0 | 106.9 | 85 | 360 |
| K = 4 | 58.0 | 2,103.0 | 177.0 | 132 | 455 |
| K = 8 | 58.2 | 3,548.2 | 307.2 | 210.5 | 621 |
| No Examiner | 58.7 | 1,251.9 | 111.9 | 68 | 272 |
| ViSA-inspired | 27.0 | 5.8 | 27.1 | 2 | 138 |
| GeoNav (adapted) | 25.6 | 35.1 | 59.9 | 13 | 302 |

In the paper's Inkling run, the full split recorded a median 1.96M prompt
tokens and 130 requests per episode, and 2,153 worker hours; `run_report`
takes each over every scored episode.

`--workers` is how many episodes fly at once, one process each. While an
episode compiles it keeps one reasoning request in flight per launched
Reasoner (L, `launch_l`: 5 in the control, K in the K-sweep); during the
sweep, one per kept Reasoner (M, `keep_m`: 3 in the control, K in the
K-sweep) plus up to
`runtime_examiner_max_concurrent` Examiner calls (3); then one Judge call. A
worker therefore holds up to 6 requests at once in the control and 11 at
K = 8, and sends a stop's SAHI tiles (Slicing Aided Hyper Inference: the
frame cut into overlapping 1008 px tiles, each segmented on its own) to the
SAM replicas together. Size `--workers` so that many requests are served
without queueing past the call timeouts
([`benchmarks/citynav/README.md`](benchmarks/citynav/README.md#timeouts));
the commands above use 32.

Behind one `SEARCH_REASONER_URL`, front several model replicas with a
prefix-cache-aware router (for example sglang-router's `cache_aware`
policy), so a Reasoner's turns keep reaching the replica that holds its
prefix. Set `SEARCH_REASONER_TIMEOUT_S` before the first episode (a resume
under another value is refused), and read the attempts timed out and
retried on `run_report --allow-partial`'s transport line over the first
hundred or so episodes before raising `--workers`. Budget about 1 to 1.5 GB
of host memory per worker, plus headroom: a worker the kernel kills for
memory takes its pool's in-flight episodes with it (they land infra and each
flies again alone; a worker that dies under an episode flying alone lands
that episode infra `WorkerDied`, and after four breaks in a row with no
episode finishing the run stops). Each worker runs its BLAS, OpenCV and tokenizer thread pools on one thread. The ortho
cache directory (`ortho/` under `SEARCH_CITYNAV_RGBD_DIR`, or the raster
directory before it exists) must be writable: the first worker to need a
block builds its filled ortho there once, and every worker maps it.
The run root needs flock: local disk, NFS with locking, or Lustre mounted
`-o flock/localflock`.

Fly two episodes end to end, on two workers as a campaign does, before a
campaign:

```bash
worlds-bench --workers 2 --limit 2 --out-dir output/smoke
python -m benchmarks.citynav.analysis.run_report output/smoke
```

A run resumes when the same command is re-run into the same `--out-dir`;
[`benchmarks/citynav/README.md`](benchmarks/citynav/README.md#resuming-a-run)
says what a resume flies again, what it refuses, and how the call timeouts,
which the manifest records, behave on a slow serve. The manifest's prompt
hash covers every tracked file under `worlds/`, its READMEs included, and a
resume after an edit there is refused, so freeze the docs before a campaign.

### Expected variation

Reasoning calls sample at temperature 1.0, so a re-run does not reproduce a
run episode for episode, and an arm's SR moves between runs; the paper's
numbers are one run per arm. For one run of n episodes at success rate p,
the 95% binomial half-width is 1.96·√(p(1 − p)/n): about ±3.1 points at
n = 1,000 and ±1.3 at n = 5,311, at p ≈ 50%. A paired comparison is
tighter than two such numbers side by side: `ab_report` pairs two arms
episode by episode and prints the delta with a seeded percentile-bootstrap
95% CI and McNemar's exact p. `ab_report output/full output/no_examiner`
prints the Examiner contrast that way; differencing two unpaired runs of
1,000 would give ±4.4.

## Flying the method

[`benchmarks/flight/`](benchmarks/flight/) runs the method with a vehicle in
the loop: the mission stays open while the vehicle flies to each stop and
reports where it is and what its camera sees.

| Part | What it does | Where |
| --- | --- | --- |
| Mission | compiles the instruction at the launch pose; at each stop the vehicle reports, segments its frame, folds it into the graph, runs the Examiner and the Reasoners' stop round, and answers with the next stop, the stops the Judge adds, or the commit | `harness.py::FlightHarness` |
| Station protocol | a ground station runs the harness as a child process and drives it in line-JSON on stdin/stdout (`catalog`, `start`, `tasking`, `at_stop` with the pose and the frame, `end`) | `stdio_server.py` |
| Tasking | an operator's revision mid-mission recompiles from the vehicle's pose over the same world state (a delta compile), and the new tour replaces the old | `FlightHarness.tasking` |
| Twin | a kinematic vehicle flies each leg at cruise on a simulated clock and observes the ortho where it arrives; a revision can land mid-leg | `twin.py` |
| As-flown replay | the twin over a sortie's recording: each mission compiled by this tree's code, and at each stop it plans, of the frames whose ground footprint covers that stop, the one whose image centre met the ground nearest it, posed through the sortie's calibration (`boresight.json`: the GNSS bias, the camera's mount and field of view) with the airframe's attitude, registered on the map's ortho (the expected view's edge structure correlated with the frame's, the shift kept at a response of 0.4 or more, a refused frame taking the shift of the registered frame nearest it in time within 60 s, else unshifted), through the same `at_stop` the station calls, which rectifies it north-up by the perspective its four ground corners give; a stop no frame covers and no frame looked within `--max-offset` (20 m) of ends the mission (`ended_by: unimaged`), and a commit the forced Judge then makes gets the same final transit as a stop-time commit | `twin.py --recording`, `recording.py`, `registration.py` |

The flight is the CityNav harness's engine driven one stop at a time: the
same config loader, block graph, segmenter client, compiler, Examiner,
Reasoners and Judge, and rows scored and landed as a bench episode's, so
`run_report` reads a flight root. `configs/stanford.yaml` is an override of
the control. Two things differ on purpose: the vehicle perceives and grades
one stop at a time, and a revision replaces the tour, its compile
continuing the live Reasoners under the mission's concept union, a
recompile with no Reasoner alive adding its union to the segmenter's
concepts ([`worlds/README.md` §8](worlds/README.md#8-the-same-method-flown-by-a-vehicle)).

With the CityNav setup above (the bake, the rasters, the split and both
endpoints), the twin flies a CityNav row over a shipped block, or an ad-hoc
`--instruction` with `--map` and `--start`:

```bash
python -m benchmarks.flight.twin --config configs/citynav.yaml --set test_unseen --mission test_unseen:0 \
  --out-root output/flight/twin
```

The paper's three missions (`benchmarks/stanford/paper_flights.json`, the
`stanford_paper` set) fly over the Roble Field district, whose OSM prior
(`tiles/roble`, which `scripts/bake_stanford.sh` bakes into
`tiles/roble_v1`) and ortho are not distributed. Replaying the sortie over
that set needs that prior and ortho (a north-up PNG over the bake's bounds,
which the frames are registered on), the sortie's recording
(`sensors.mcap`) and calibration (`boresight.json`), which are not
distributed either, and the `flight` extra's two packages, which the lock
does not carry (`pip install 'mcap>=1.1' 'pyproj>=3.6'`):

```bash
SEARCH_CITYNAV_TILES=tiles/roble_v1 python -m benchmarks.flight.twin \
  --recording SORTIE/recording/sensors.mcap --boresight SORTIE/recording/boresight.json \
  --ortho ROBLE_ORTHO.png --out-root output/flight/asflown
```

Each mission's attempt directory holds `frames.jsonl` (the recording's
sequence number, time, attitude, registration, registered pose, ground
corners, and the point it looked at before registration, which picked it,
for each frame served), `conversation.jsonl` (the compiles, the Examiner's
verdicts, the commit) and `flight/commit_decision.json`.

## Citation

```bibtex
@article{holt2026worlds,
  title   = {Structured World-State Reasoning for Agentic Robotic Search},
  author  = {Holt, Finley R. and Pabon, Luis A. and Alora, John Irvin and Frey, Jonas and Pavone, Marco},
  journal = {arXiv preprint arXiv:2609.23841},
  year    = {2026}
}
```

WORLDS evaluates on CityNav (Lee et al., ICCV 2025,
[arXiv:2406.14240](https://arxiv.org/abs/2406.14240)), built on SensatUrban and
CityRefer; please cite them as well.

## License

The code is MIT ([`LICENSE`](LICENSE)). Code and data from other projects
carry their own terms, listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The prior in
`tiles/citynav_2m_osmv3/` is derived from OpenStreetMap, © OpenStreetMap
contributors, and distributed under the
[ODbL](https://opendatacommons.org/licenses/odbl/1-0/). CityNav, CityRefer,
and SensatUrban carry their own terms.

The authors thank the Naval Postgraduate School High Performance Computing team
for their support.
