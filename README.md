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
micromamba create -y -f environment.yml && micromamba activate worlds
pip install -e . --no-deps            # installs the `worlds-bench` CLI
```

`--recursive` pulls the pinned CityNav submodule (`third_party/citynav`).

Reproducing the result takes **three** environments. Only `worlds` is needed to
install the CLI. The GPU stack lives in its own env so the benchmark host stays
CPU-only and perception can run on a different box; the rasterizer lives in a
third because `pdal` is conda-forge-only and is not needed at run time.

| Env | Needed for | Create it with |
| --- | --- | --- |
| `worlds` | the benchmark, and bake steps 2-3 | `micromamba create -y -f environment.yml` |
| `worlds-sam` | SAM 3.1 perception (GPU) | see [`serving/sam/README.md`](serving/sam/README.md) |
| `rasterize` | bake step 1 only (`pdal` is conda-forge-only) | `micromamba create -y -f scripts/rasterize-environment.yml` |

`scripts/run_local.sh` expects `worlds` and `worlds-sam` on the box;
`scripts/bake_data.sh` additionally needs `rasterize`, passed as
`RASTERIZE_ENV`.

The `worlds` env also needs **cupy**, which is not in `environment.yml` because
the right build depends on your CUDA version:

```bash
micromamba install -c conda-forge cupy      # or: pip install cupy-cuda12x
```

It is required to *run* the benchmark, not to bake the data. The bake falls
back to numpy when cupy is absent; the runtime detection merge does not, so an
episode without cupy fails partway through, after the LLM calls have been paid
for. `worlds-bench --check` reports whether it is usable.

Each env also has a `*.lock.yml` beside its `environment.yml`: a fully pinned
linux-64 solve, for when you want the exact package set rather than whatever
conda-forge resolves today. Create from the lock instead to use it. Or skip
conda entirely and build the three images in [`docker/`](docker/README.md),
which are built from those locks.

The `facebook/sam3.1` weights are **gated**. Request access on the Hub and run
`hf auth login` (or set `HF_TOKEN`) before the first SAM server start, or the
checkpoint download 401s.

## Before the first run

A run needs three things, wherever you host them. `worlds-bench` errors out
without them, so set them up in this order.

1. **CityNav data. Budget the most time here.** Nothing is auto-downloaded.
   `scripts/fetch_upstream.sh` scaffolds the tree and prints a manifest of three
   separate sources you fetch by hand (CityNav splits, CityRefer
   `objects.json`, SensatUrban block PLYs). SensatUrban is **registration-gated
   behind a request form**: access is granted by a human, on their schedule, so
   submit that request before anything else. Once the files are in place, bake
   them:

   ```bash
   scripts/fetch_upstream.sh    # prints the manifest; downloads nothing
   # ...fetch the three sources by hand into $CITYNAV_ROOT...
   RASTERIZE_ENV="$(micromamba run -n rasterize which python)" scripts/bake_data.sh
   ```

   Step 1 of the bake runs upstream's PDAL rasterizer, which is why
   `RASTERIZE_ENV` must point at the `rasterize` env's python; steps 2-3 run in
   `worlds`.

2. **An LLM endpoint** for the Reasoners, Examiner, and Judge: any
   OpenAI-compatible API (a hosted key, or self-served vLLM). Set `LLM_BASE_URL`
   / `LLM_MODEL` / `LLM_API_KEY` in `.env` (`cp .env.example .env`). The
   validated model is **Qwen3.6-35B-A3B** (`qwen/qwen3.6-35b-a3b` on OpenRouter);
   reproducing 45.28% needs it specifically. Any substitute must support
   **vision, tool/function-calling, and structured (JSON-schema) output** — the
   pipeline uses all three, so a vision-only model fails mid-run.

3. **A SAM 3.1 server** for perception: the one GPU component. Set the
   `worlds-sam` env up per [`serving/sam/README.md`](serving/sam/README.md),
   authenticate for the gated weights, then start it with
   `scripts/serve_sam.sh` and point `SAM_VIDEO_SERVER_URL` at it.

Then confirm all four before spending a run:

```bash
worlds-bench --check
```

It probes the config, the baked data, every SAM replica, and the LLM endpoint,
prints one line each, and exits non-zero on the first thing you would have to
fix. The LLM probe reports the model id actually sent on the wire, which is
worth reading: a shell or `.env` `LLM_MODEL` overrides the config's
`llm_model`, so this is where you catch a run that would have silently used the
wrong model.

## Running the benchmark

```bash
worlds-bench --split test_unseen --limit 1     # smoke test: plumbing only
worlds-bench --split test_unseen --workers 8   # the full 5,311-episode split
```

Run `--limit 1` first to verify the install: it exercises data, SAM, and the LLM
end to end. Read it as a plumbing check only. SR over one episode is 0.0 or 1.0,
and every reasoning call samples at `temperature=1.0`
(`worlds/llm/sampling.py`), so the same episode legitimately flips between runs.
Any run that completes and prints metrics has proven the install, `SR 0.0`
included. The 45.28% figure is the mean over all 5,311 `test_unseen` episodes
and only reproduces on the full split.

On a single GPU box, `scripts/run_local.sh` runs the whole thing with one
command; it starts the SAM server, points the run at it, and stops it on exit.
Same arguments:

```bash
scripts/run_local.sh --split test_unseen --limit 1
```

Each run writes `output/citynav/{predictions.jsonl,summary.json}` and prints
SR / NE / OSR.

`configs/citynav.yaml` is the exact configuration behind the 45.28% number. See
[`worlds/README.md`](worlds/README.md) for the paper's frozen hyper-parameters.

## Repository layout

| Path | What it holds |
| --- | --- |
| [`worlds/README.md`](worlds/README.md) | The architecture reference: pipeline, paper → code map, configuration. |
| `worlds/sws/` | The Structured World State: graph model, OSM seeding, runtime detection merge. |
| `worlds/perception/` | SAM 3 adapter, the CityNav nadir crop, geolocation, viewpoint resolution. |
| `worlds/search/` | The reasoning engine: compiler, K Reasoners, Examiner, Judge, tour synthesis. |
| `worlds/bench/` | The CityNav harness, per-episode runner, metrics, and the `worlds-bench` CLI. |
| `serving/sam/` | The SAM 3.1 HTTP service (its own environment). |
| [`docker/`](docker/README.md) | One image per environment, built from the pinned locks. |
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
