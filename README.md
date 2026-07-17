# WORLDS

**Structured World-State Reasoning for Agentic Robotic Search** &nbsp;·&nbsp; CoRL 2026 &nbsp;·&nbsp; MIT License

<p align="center">
  <img src="assets/hero.png" alt="WORLDS overview: an operator task and multimodal evidence ground a Structured World State; Reasoners compile hypotheses, questions, and viewpoints into one sensing tour; perception answers the questions; a Judge commits the target." width="100%">
</p>

WORLDS turns a natural-language search instruction (*"the maintenance building
on the north service road"*) into a target commitment on a city-scale map.
It grounds the instruction against a **Structured World State (SWS)**, an object
graph seeded from OpenStreetMap priors and updated by SAM 3 perception. **K
parallel Reasoners** each interpret the instruction, ground it against the SWS,
and commit a hypothesis with the views that would confirm it; a deterministic
stage compiles those into one sensing tour; a multimodal **Examiner** verifies
each (object, predicate) per view; and a **Judge** commits the target. On CityNav
`test_unseen` (all 5,311 episodes) WORLDS reaches **SR 45.28%**: a new state of
the art, up from the prior 36.11% best (the OpenStreetMap prior alone scores
**44.1%**).

This repository reproduces that result. The full code map (pipeline,
paper-concept → code, configuration) lives in
[**`worlds/README.md`**](worlds/README.md).

## Installation

```bash
git clone --recursive https://github.com/FinleyHolt/WORLDS.git && cd WORLDS
micromamba create -f environment.yml && micromamba activate worlds
pip install -e . --no-deps            # installs the `worlds-bench` CLI
```

`--recursive` pulls the pinned CityNav submodule (`third_party/citynav`).

Perception runs in a **second, dedicated environment** (the GPU stack is kept out
of the `worlds` env). Create it once per
[`serving/sam/README.md`](serving/sam/README.md): `worlds-sam`, plus the FAIR
`sam3` package and gated `facebook/sam3.1` weights. `scripts/run_local.sh`
expects both environments (`worlds` and `worlds-sam`) on the box.

## Running the benchmark

```bash
worlds-bench --split test_unseen --limit 1     # one episode, end to end
worlds-bench --split test_unseen --workers 8   # the full 5,311-episode split
```

On a single GPU box, `scripts/run_local.sh` runs the whole thing with one
command; it starts the SAM server, points the run at it, and stops it on exit.
Same arguments:

```bash
scripts/run_local.sh --split test_unseen --limit 1
```

Each run writes `output/citynav/{predictions.jsonl,summary.json}` and prints
SR / NE / OSR. A run needs three things, wherever you host them:

- **An LLM endpoint** for the Reasoners, Examiner, and Judge: any
  OpenAI-compatible API (a hosted key, or self-served vLLM). Set `LLM_BASE_URL`
  / `LLM_MODEL` / `LLM_API_KEY` in `.env` (`cp .env.example .env`). The
  validated model is **Qwen3.6-35B-A3B** (`qwen/qwen3.6-35b-a3b` on OpenRouter);
  reproducing 45.28% needs it specifically. Any substitute must support
  **vision, tool/function-calling, and structured (JSON-schema) output** — the
  pipeline uses all three, so a vision-only model fails mid-run.
- **A SAM 3.1 server** for perception: the one GPU component. Start it with
  `scripts/serve_sam.sh` and point `SAM_VIDEO_SERVER_URL` at it.
- **Baked CityNav data.** `scripts/fetch_upstream.sh` prints the one-time
  download manifest; `scripts/bake_data.sh` builds the tiles and SWS graphs.

`configs/citynav.yaml` is the exact configuration behind the 45.28% number. See
[`worlds/README.md`](worlds/README.md) for the full two-environment setup and
the paper's frozen hyper-parameters.

## Repository layout

| Path | What it holds |
| --- | --- |
| [`worlds/README.md`](worlds/README.md) | The architecture reference: pipeline, paper → code map, configuration. |
| `worlds/sws/` | The Structured World State: graph model, OSM seeding, runtime detection merge. |
| `worlds/perception/` | SAM 3 adapter, the CityNav nadir crop, geolocation, viewpoint resolution. |
| `worlds/search/` | The reasoning engine: compiler, K Reasoners, Examiner, Judge, tour synthesis. |
| `worlds/bench/` | The CityNav harness, per-episode runner, metrics, and the `worlds-bench` CLI. |
| `serving/sam/` | The SAM 3.1 HTTP service (its own environment). |
| `third_party/citynav` | The upstream CityNav benchmark (Lee et al., 2024), pinned. |

## Citation

If you use this code, please cite WORLDS and the CityNav benchmark it evaluates
on:

```bibtex
@misc{holt2026worlds,
  title  = {Structured World-State Reasoning for Agentic Robotic Search},
  author = {Holt, Finley},
  year   = {2026},
  note   = {CoRL 2026},
  url    = {https://github.com/FinleyHolt/WORLDS}
}

@article{lee2024citynav,
  title   = {CityNav: Language-Goal Aerial Navigation Dataset with Geographic Information},
  author  = {Lee, Jungdae and others},
  journal = {arXiv preprint arXiv:2406.14240},
  year    = {2024}
}
```
