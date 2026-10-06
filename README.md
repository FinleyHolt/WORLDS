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
  and the questions asked of it), its stops chosen as a set cover and ordered
  as an open path.
- A multimodal **Examiner** grades each question against each stop's marked
  frame, and a **Judge** commits a graph object or requests another pass.

No weights are trained on the benchmark. Every agent role runs the frozen
[Inkling-Small-NVFP4](https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4),
and perception runs [SAM 3.1](https://huggingface.co/facebook/sam3.1).

## Results

CityNav `test_unseen`, scored on the drone's final pose against the target's
20 m region within a 200-action budget (Table I of the paper):

| Method | Episodes | SR (%) | OSR (%) | SPL |
| --- | ---: | ---: | ---: | ---: |
| *Published, each method's own inputs and budget* | | | | |
| GeoNav | | 25.9 | 41.6 | 0.160 |
| CLOSER-VLN | | 32.0 | 43.5 | 0.213 |
| ViSA | | 36.1 | 43.4 | 0.273 |
| **WORLDS** | 5,311 | **51.8** | **68.6** | **0.445** |
| *Shared episodes and inputs* | | | | |
| **WORLDS (control)** | 1,000 | **50.0** | **65.6** | **0.427** |
| No Examiner | 1,000 | 44.1 | 61.8 | 0.385 |
| One Reasoner (K = 1) | 1,000 | 46.7 | 62.4 | 0.411 |
| ViSA-inspired (adapted) | 1,000 | 27.9 | 56.5 | 0.212 |
| GeoNav (adapted) | 1,000 | 27.7 | 60.7 | 0.163 |

WORLDS runs under an OSM-only prior and a high-resolution orthographic
observation, which differ from the published baselines' native protocols. The
lower block holds the model, prior, observation backend, perception model,
executor, budget, and episode IDs fixed and varies only the policy; both
adapted baselines are in [`baselines/`](baselines/README.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.png">
    <img src="assets/results.png" width="100%" alt="Four panels. (a) On the shared 1,000 episodes, success rises from 46.7% at one Reasoner to 49.5, 51.4, and 51.8% at two, four, and eight. (b) On the same episodes, the Examiner raises success from 44.1% to 50.0%. (c) On the 5,300 replayable full-split episodes, the same recorded decisions score 44.0% at 100 actions and 51.9% at 200. (d) On the shared 1,000, WORLDS keeps converting generated tokens into success from 11k to 130k tokens per episode; ViSA-inspired and adapted GeoNav plateau below 30%.">
  </picture>
</p>

Observation-based verification by the Examiner contributes 5.9 points (149
episodes succeed only with it, 90 only without it). Going from one Reasoner to
eight requests 2.5× as many map objects at 0.26 additional sensing stops. At
reasoning effort 0.9, WORLDS reaches 46.5% with 9.4% fewer generated tokens
than adapted GeoNav spends for 27.7%.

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
the graph. The aircraft's ground station drives the same engine through
[`benchmarks/flight/stdio_server.py`](benchmarks/flight/stdio_server.py); the
campus prior and imagery are not distributed.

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
fresh solve. Both are for Linux x86-64 (cupy has no macOS build). The env
takes about 3.8 GB on disk from a 1.4 GB download; 1.6 GB of the 3.8 is cupy
and its CUDA 13 libraries, which only the bake's graph-edge step uses: on an
NVIDIA GPU with a driver of the R580 branch or newer when one is present,
else in numpy, with identical edges.

The benchmark flies its episodes on the CPU, as a client of two HTTP
endpoints that you provide (next section); this repository ships no model
serving.

## Endpoints

Copy `.env.example` to `.env` and point it at both.

**Reasoning: an OpenAI-style chat endpoint** (`SEARCH_REASONER_URL`, one
URL, and `LLM_API_KEY`). The Reasoners, Examiner, and Judge post to
`/v1/chat/completions`, and the endpoint must accept more than the OpenAI
fields: every request carries `top_k`, `chat_template_kwargs`
(`enable_thinking`), and `reasoning_effort` as a string, all at the top
level; Reasoner and Examiner tool turns send `tools` with `tool_choice:
"auto"`; structured steps send a `response_format` JSON schema with `strict:
true`; and replies are read from `message.content`, `message.tool_calls`,
`message.reasoning` (or `reasoning_content`), and `usage`
([what the endpoint must accept](worlds/llm/README.md#what-the-endpoint-must-accept)).
The paper's runs used SGLang. Every config names its reasoning effort, which
the client sends on every Reasoner, Examiner, and Judge call;
`SEARCH_SAMPLING_REASONING_EFFORT` overrides it.

Discovery reads `/v1/models`, which must list exactly one model with its
context window (`max_model_len`). An endpoint that lists several, or reports no
window, is pinned with `SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>`
(for example `inkling-small:262144`; a served LoRA adapter is
`<base>:<adapter>:<max_model_len>`): the id must be one the endpoint serves,
and a window it does report must equal the pin. `LLM_MODEL` overrides the id
requests are sent under. Discovery also loads the served model's tokenizer from
Hugging Face to size prompts: `thinkingmachines/Inkling-Small-NVFP4` for the
id `inkling-small`, otherwise the served id itself. When that names no loadable
tokenizer (a local alias, an offline host), set `SEARCH_COMPACT_TOKENIZER_NAME`
to the repo or local directory that carries it.

The paper's runs used:

| Setting | Value |
| --- | --- |
| Model | `thinkingmachines/Inkling-Small-NVFP4` (276B total, 12B active), served as `inkling-small` |
| Context | 262,144 tokens. Reasoner, Examiner, and Judge requests send no `max_tokens`, so the serve bounds an answer (at most the window less the prompt). The client's output reserve, min(40,000, window/4), is recorded in the manifest; the baselines cap a reasoning call at the same 40,000 (`baselines/seam.py::FREE_CALL_MAX_TOKENS`); compaction calls cap at 2,048 |
| Sampling | temperature 1.0, passed where each call is built ([`worlds/llm/sampling.py`](worlds/llm/sampling.py)`::thinking_sampling_kwargs`; 0.6 for the ViSA-inspired baseline, `baselines/seam.py`); top-p 0.95 and top-k 64 ([`worlds/llm/model_card.py`](worlds/llm/model_card.py)); no presence penalty |
| Reasoning effort | 0.99 on every Reasoner, Examiner, and Judge call; context compaction always sends `none` (thinking off), at every effort setting |
| Serving | SGLang 0.5.18 with the Inkling reasoning and tool-call parsers, one replica per B300 GPU |

**Perception: a SAM 3.1 segmentation endpoint** (`SAM_SERVER_URL`, one URL
per replica, comma-separated). Each `/segment` call goes to the replica with
the least expected wait, its recent round trip times one more than the calls
this process already has on it; a replica not yet measured, or passed over 40
times, is tried next ([`detect_client.py`](worlds/perception/sam/detect_client.py)`::_pick_url`).
Any server that speaks this contract works:

- `GET /health` returns 2xx JSON. If the payload has a `service` field, it
  contains `sam`.
- `POST /segment` takes JSON `{image_b64, concepts, score_threshold,
  min_area_px, max_per_image, resolution}`: a base64 lossless RGB PNG, always
  1008 × 1008 (one SAHI tile; a smaller frame is resized and letterboxed), the
  episode's concept prompts, and the client's thresholds (0.3, 32 px, 1024,
  1008).
- The response is `{image_shape_hw, detections}`, each detection
  `{label, score, object_id, pixel_bbox_rcrc, mask_shape, mask_zpacked_b64}`:
  the concept string, its score, an id unique within the image, an inclusive
  `[r0, c0, r1, c1]` box in the posted image, and the box crop's binary mask as
  base64 of zlib of `numpy.packbits` over the row-major crop
  ([`worlds/util/mask_codec.py`](worlds/util/mask_codec.py)). Empty masks are
  omitted.
- A connection or read error, or a 502, 503, or 504, is retried up to three
  times at the same replica; any other 5xx, a 408 or 429, or those retries
  spent, moves the call to a newly picked replica, three attempts in all. Any
  other 4xx is the client's own request refused: the episode lands
  `crashed`, scored. A frame whose tiles all fail ends the episode as
  `infra`, which a resume flies again; a frame with some tiles failed keeps
  the rest, says so in the log, and counts them on the row
  (`metrics.sam_tiles_failed`).

The `facebook/sam3.1` weights are gated on Hugging Face: request access before
downloading them. The paper's server ran that image model with every concept as
one batched query at 1008 px, keeping masks with score ≥ 0.3 and area ≥ 32
px, ordered by concept then descending score.

## Reproducing the CityNav results

**1. Data.** Nothing downloads automatically. `scripts/fetch_upstream.sh`
creates `$CITYNAV_ROOT`, prints where each source goes (the CityNav episode
splits, CityRefer's `objects.json`, which is the scorer's answer key and no
model input reads, and the SensatUrban point clouds), and checks every file
against the sha256 the paper's runs read. SensatUrban access is granted by
request form, so submit that first.

**2. Bake.** The OpenStreetMap prior the paper flew ships in
[`tiles/citynav_2m_osmv3/`](tiles/README.md): 8,450 OSM objects over 34
blocks. The bake rasterizes the point clouds into the 0.1 m/px orthophoto
(step 1, in the `rasterize` env) and builds the Structured World State graph
per block from the prior (step 2, on a GPU when cupy finds one, else in
numpy):

```bash
micromamba create -y -f scripts/rasterize.lock.yml
RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
```

**3. Check.** Probe the config, the bake, the split file, every SAM replica,
and the reasoning endpoint once:

```bash
worlds-bench --check
```

It prints the served model, its context window, and its tokenizer, and fails
if the episode split is not the paper's.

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
and a `run_manifest.json` with the git commit, the config resolved through its
`base:` chain and that resolved config's sha, the served model, the arm's
settings, and the hashes of the bake, the split, and the answer key:

```bash
python -m benchmarks.citynav.analysis.run_report output/full
python -m benchmarks.citynav.analysis.ab_report output/full output/no_examiner
```

[`benchmarks/citynav/analysis/`](benchmarks/citynav/analysis/README.md) maps
every number in the paper to the reader and command that derive it.

### Compute and running a campaign

What each arm spent on the shared 1,000 episodes (Table III of the paper;
tokens are per-episode means, requests per-episode medians, and worker hours
the sum of episode wall clocks under parallel serving):

| Arm | SR (%) | Input tokens (k) | Generated tokens (k) | Requests | Worker hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 50.0 | 1,639.7 | 132.6 | 115 | 372 |
| K = 1 | 46.7 | 587.5 | 50.0 | 45 | 355 |
| K = 2 | 49.5 | 979.7 | 78.5 | 72 | 424 |
| K = 4 | 51.4 | 1,687.2 | 131.5 | 118 | 503 |
| K = 8 | 51.8 | 2,908.1 | 230.8 | 196 | 611 |
| No Examiner | 44.1 | 1,102.5 | 102.9 | 67 | 145 |
| ViSA-inspired | 27.9 | 5.7 | 22.3 | 2 | 149 |
| GeoNav (adapted) | 27.7 | 33.6 | 42.3 | 13 | 266 |

The full split recorded a median 1.63M prompt tokens and 114 requests per
episode over all 5,311 scored episodes, and 1,936 worker hours.
It was served by six B300 replicas of the model across two GB300 nodes.

`--workers` is how many episodes fly at once, one process each. While an
episode compiles it keeps one reasoning request in flight per launched
Reasoner (L, `launch_l`: 5 in the control, K in the K-sweep); during the
sweep, one per kept Reasoner (M, `keep_m`: 3) plus up to
`runtime_examiner_max_concurrent` Examiner calls (3); then one Judge call. A
worker therefore holds up to 6 requests at once in the control and 11 at
K = 8, and a stop's SAHI tiles go to the SAM replicas together. Size
`--workers` so that many requests are served without queueing past the
timeouts below; the commands above use 32.

Fly one episode end to end before a campaign:

```bash
worlds-bench --limit 1 --out-dir output/smoke
python -m benchmarks.citynav.analysis.run_report output/smoke
```

**Resuming.** Re-run the same command into the same `--out-dir`. Every
selected episode that already has a scored row in `episodes.jsonl` is
skipped, whether `ok` or `crashed` (an exception the method raised is a
scored zero and is not retried). An episode with no row, because the run
stopped mid-flight, flies again, as does one whose only rows are `infra` (the
attempt never got a fair run: an endpoint fault, a CUDA out-of-memory), up to
`--max-infra-attempts` (3) of them; past that the episode is left out and
reported as persistent infra with its errors, by the run and by
`run_report`, until the cap is raised. Each attempt gets its own directory
and earlier ones stay on disk. A run holds its root for its lifetime
(`.worlds-bench.lock`), and a second run into the same root is refused. Before any episode flies, the run compares itself with the root's
`run_manifest.json` and refuses, naming each key, if the resolved config,
the split or selection, the served model, the bake, the split's or answer
key's hash, the ortho rasters, the served prompts, the arm's environment
flags or the method stamp differ; a new identity takes a new `--out-dir`. A
different git commit, host or `--workers` is recorded in the manifest's
`resumes`, not refused.

**Timeouts.** `SEARCH_REASONER_TIMEOUT_S` (default 240 s) is how long one
Reasoner call waits for its answer; the Examiner's is the config's
`examiner_timeout_s` (600 s). A call that outruns its timeout is abandoned
and sent again, and the re-send samples a new answer, so on a serve slower
than the timeout the Reasoners spend tokens on answers nobody reads and
answer differently. Raise it for a slow serve (`.env.example` shows 3600).
It is one of the arm's flags the manifest records, so set it before the first
episode: a resume under another value is refused.

### Expected variation

Reasoning calls sample at temperature 1.0, so a re-run does not reproduce a
run episode for episode, and an arm's SR moves between runs; the paper's
numbers are one run per arm. For one run of n episodes at success rate p,
the 95% binomial half-width is 1.96·√(p(1 − p)/n): about ±3.1 points at
n = 1,000 and ±1.3 at n = 5,311, at p ≈ 50%. A paired comparison is
tighter than two such numbers side by side: `ab_report` pairs two arms
episode by episode and prints the delta with a seeded percentile-bootstrap
95% CI and McNemar's exact p. For the Examiner contrast (149 episodes
succeed only with it, 90 only without), `ab_report output/full
output/no_examiner` prints B − A = −5.9 points, 95% CI −8.9 to −2.9, where
differencing two unpaired runs of 1,000 would give ±4.4.

## Repository layout

| Path | Contents |
| --- | --- |
| [`worlds/`](worlds/README.md) | The method: Structured World State, perception client, Reasoners, Examiner, Judge, tour synthesis, and the LLM client. It imports nothing from the harnesses. Its README maps the paper's concepts to code. |
| [`baselines/`](baselines/README.md) | The adapted GeoNav and ViSA-inspired policies, and every substitution each makes. |
| [`benchmarks/citynav/`](benchmarks/citynav/README.md) | The CityNav harness: the `worlds-bench` runner (`run/`), scoring, the bake, the row contract, run manifest, and offline readers. |
| `benchmarks/flight/` | The same engine flown by a vehicle: the stdio protocol a ground station drives, and a kinematic twin over a recorded sortie. |
| `configs/` | The control, `citynav.yaml`, which declares every key an override may set (a key it leaves out keeps `run/config.py::RunConfig`'s default), and its ablations, the baselines and the Stanford flight, each an override whose `base:` names `citynav.yaml` and holds only the keys it changes; tests pin that. |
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
