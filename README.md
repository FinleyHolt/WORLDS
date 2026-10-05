<h1 align="center">WORLDS</h1>

<p align="center">
  <b>Structured World-State Reasoning for Agentic Robotic Search</b><br>
  Finley R. Holt, Luis A. Pabon, John Irvin Alora, Jonas Frey, Marco Pavone<br>
  Stanford University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.23841"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2609.23841-b31b1b.svg"></a>
  <a href="https://github.com/FinleyHolt/WORLDS/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FinleyHolt/WORLDS/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
</p>

<p align="center">
  <img src="assets/overview.webp" width="100%" alt="WORLDS overview. An OpenStreetMap prior seeds a Structured World State graph that runtime perception updates. Parallel Reasoners interpret the instruction, ground it as competing candidates, and ask predicate questions of specific graph objects. One shared sensing tour gathers the views; an Examiner grades each observation PASS, FAIL, or UNKNOWN; the Reasoners revise their rankings; a Judge selects the target or requests another pass.">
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
- **One shared sensing tour** serves every Reasoner's view requests, chosen as
  a set cover and ordered as an open path.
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
  <img src="assets/results.png" width="100%" alt="Four panels on the shared 1,000 episodes. (a) Success rises from 46.7% at one Reasoner to 49.5, 51.4, and 51.8% at two, four, and eight. (b) The Examiner raises success from 44.1% to 50.0%. (c) The same recorded decisions score 44.0% at 100 actions and 51.9% at 200. (d) WORLDS keeps converting generated tokens into success from 11k to 130k tokens per episode; ViSA-inspired and adapted GeoNav plateau below 30%.">
</p>

Observation-based verification by the Examiner contributes 5.9 points (149
episodes succeed only with it, 90 only without it). Going from one Reasoner to
eight requests 2.5× as many map objects at 0.26 additional sensing stops. At
reasoning effort 0.9, WORLDS reaches 46.5% with 9.4% fewer generated tokens
than adapted GeoNav spends for 27.7%.

### On a quadrotor

<p align="center">
  <img src="assets/quadrotor.webp" width="100%" alt="The recorded flight trajectory over an aerial basemap visits three generated sensing waypoints, with onboard frames of the parking lot, the pool, and the red SUV on the top deck of a parking garage, enlarged in a gold box.">
</p>

A PX4 quadrotor (Raspberry Pi 5, IMX290 camera) flew the three sensing
waypoints WORLDS compiled from an OSM-seeded map, arriving within 2.5 to 5.8 m
of each. An image-datalink failure kept the frames from reaching the agents in
flight; processing the recorded images after landing, WORLDS selected the
intended target in all three tasks: a parking lot grounded through its
relation to a named building, a pool selected despite a contradicting
directional cue, and a red SUV absent from the map that perception added to
the graph. The aircraft's ground station drives the same engine through
[`benchmarks/flight/stdio_server.py`](benchmarks/flight/stdio_server.py).

## Installation

```bash
git clone --recursive https://github.com/FinleyHolt/WORLDS.git && cd WORLDS
micromamba create -y -f environment.yml && micromamba activate worlds
pip install -e . --no-deps            # the worlds-bench CLI
```

The benchmark process runs on the CPU and calls two HTTP services: SAM 3.1 on a
GPU, and an OpenAI-compatible endpoint for the Reasoners, Examiner, and Judge.
[`serving/README.md`](serving/README.md) sets up both, including the exact
SGLang command for the paper's model.

## Reproducing the CityNav results

**1. Data.** Nothing downloads automatically. `scripts/fetch_upstream.sh`
creates `$CITYNAV_ROOT` and prints where each source goes: the CityNav
episode splits, CityRefer's `objects.json` (the scorer's answer key, which no
model input reads), and the SensatUrban point clouds. SensatUrban access is
granted by request form, so submit that first.

**2. Bake.** The OpenStreetMap prior the paper flew ships in
[`tiles/citynav_2m_osmv3/`](tiles/README.md): 8,450 OSM objects over 34
blocks. The bake rasterizes the point clouds into the 0.1 m/px orthophoto
(step 1, in the `rasterize` env) and builds the Structured World State graph
per block from the prior (step 2, on a GPU):

```bash
micromamba create -y -f scripts/rasterize-environment.yml
RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
```

**3. Check.** Copy `.env.example` to `.env`, point it at the two services, and
probe everything once:

```bash
worlds-bench --check
```

It checks the config, the bake, and every SAM replica, then discovers the
reasoning endpoint the way a run does and prints the served model, its context
window, and its tokenizer.

**4. Run.** Each row of the paper's tables is one config over one episode
selection. The shared 1,000 episodes are the 1,000 after the first 2,656 of a
seed-1234 shuffle:

```bash
worlds-bench --workers 32 --out-dir output/full          # all 5,311 episodes

# the shared 1,000: the control, then any arm
worlds-bench --workers 32 --sample-seed 1234 --sample-offset 2656 --limit 1000 \
    --out-dir output/control
worlds-bench --workers 32 --sample-seed 1234 --sample-offset 2656 --limit 1000 \
    --config configs/abl/no_examiner.yaml --out-dir output/no_examiner
```

| Paper result | Config or reader |
| --- | --- |
| Full split, control (Table I) | `configs/citynav.yaml` (the default) |
| Examiner ablation | `configs/abl/no_examiner.yaml` |
| Reasoner sweep (Fig. 3a, Table II) | `configs/abl/reasoners_{1,2,4,8}.yaml` |
| Adapted baselines | `configs/baseline_geonav.yaml`, `configs/baseline_visa.yaml` |
| 100-action budget (Fig. 3c) | `python -m benchmarks.citynav.analysis.replay_at_budget --budget 100 output/full` |
| Reasoning-effort sweep (Fig. 3d) | the control config with `SEARCH_SAMPLING_REASONING_EFFORT=<setting>` |

**5. Read.** Every run root holds `episodes.jsonl`, one directory per attempt,
and a `run_manifest.json` with the git commit, config sha, bake sha, and
served model:

```bash
python -m benchmarks.citynav.analysis.run_report output/full
python -m benchmarks.citynav.analysis.ab_report output/control output/no_examiner
```

[`benchmarks/citynav/analysis/`](benchmarks/citynav/analysis/README.md) maps
each number in the paper to the reader that derives it. Reasoning calls sample
at temperature 1.0, so a single episode can flip between runs; the paper's
figures are means over the episode sets above, one run per arm.

This release is the implementation the reasoning-effort sweep ran, plus one
fix the paper's runs did not have: each stop is examined on its own frame.
Every paper run drew the Examiner's marked view only while at most two stops
had been flown, from the latest frame, and graded later stops from text; the
paper describes it that way. A paired re-run on the 286 shared episodes the
fix can change measured it at +0.4 points of SR (95% CI -5.6 to +6.3). Table I's runs used an earlier revision with
three further differences, and every run manifest stamps its revision:

- Sampling sent temperature 1.0, top-p 0.95, and presence penalty 1.5 (its
  top-k and min-p rode an `extra_body` key that SGLang ignores); this release
  sends Inkling's card values: top-p 0.95, top-k 64, no penalty.
- Compaction summaries ran at the serve's 0.99 effort; this release requests
  `none` for them.
- A structured answer that followed a leaked reasoning block failed to parse;
  this release reads it.

## Repository layout

| Path | Contents |
| --- | --- |
| [`worlds/`](worlds/README.md) | The method: Structured World State, perception, Reasoners, Examiner, Judge, tour synthesis, and the episode runner. Its README maps the paper's concepts to code. |
| [`baselines/`](baselines/README.md) | The adapted GeoNav and ViSA-inspired policies, and every substitution each makes. |
| `benchmarks/citynav/` | The CityNav row contract, run manifest, and offline readers. |
| `benchmarks/flight/` | The same engine flown by a vehicle: the stdio protocol a ground station drives, and a kinematic twin. |
| `configs/` | The control, its ablations, and the baselines; each differs from `citynav.yaml` by the keys its header names, and tests pin that. |
| [`serving/`](serving/README.md) | The SAM 3.1 server and the reasoning-model serve. |
| [`tiles/`](tiles/README.md) | The OpenStreetMap prior; local bakes land beside it. |
| `scripts/` | Data scaffolding and the bake. |
| `third_party/citynav` | The upstream CityNav benchmark, pinned. |

`ruff check .` and `pytest` are the gate. With a bake present, a further ~130
tests check it against the prior: every node OSM-sourced, no CityRefer field,
node counts matching the source rows.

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

The code is MIT ([`LICENSE`](LICENSE)). The prior in `tiles/citynav_2m_osmv3/`
is derived from OpenStreetMap, © OpenStreetMap contributors, and distributed
under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/). CityNav,
CityRefer, and SensatUrban carry their own terms.

The authors thank the Naval Postgraduate School High Performance Computing team
for their support.
