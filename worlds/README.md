# WORLDS code map

You've read *Structured World-State Reasoning for Agentic Robotic Search*
(CoRL 2026). This document does not re-explain the method — the paper is the
reference for that. It maps the paper's concepts onto the code, tells you what
the code calls things, and shows how to trace one episode through the source.

Two model-naming reconciliations, so they never surprise you. The segmenter is
*SAM 3* in the paper, but every artifact in the tree — model id, weights repo,
env var, engine file — is *SAM 3.1* / `facebook/sam3.1`. The reasoning LLM is
*Qwen3.6-35B-A3B* in prose, `qwen/qwen3.6-35b-a3b` as the `LLM_MODEL` wire id,
and `qwen36-35b-a3b` as the yaml `llm_model` / served-model-name;
`worlds/llm/tokenizer.py` maps both wire spellings back for tokenisation.

---

## 1. Where things run

Three processes. `worlds-bench` drives an episode and loads no model
in-process, so it runs anywhere (CPU or GPU); it calls two HTTP servers — a
SAM 3.1 segmentation server (needs a GPU) and any OpenAI-compatible LLM
endpoint. The CityNav observation warp runs upstream's own code from the pinned
`third_party/citynav` submodule (patch inventory:
[`VENDOR.md`](../worlds/perception/citynav_native/VENDOR.md)).

```
  ┌────────────────────────────┐  HTTP  ┌──────────────────────────┐
  │     worlds-bench process   │◄──────►│   SAM 3.1 server (GPU)   │
  │  worlds/bench   (episode   │        │   serving/sam/           │
  │    loop, eval, flight)     │        │   facebook/sam3.1        │
  │  worlds/search  (Reasoners,│        └──────────────────────────┘
  │    Examiner, Judge, tour)  │  HTTP  ┌──────────────────────────┐
  │  worlds/sws     (graph)    │◄──────►│  OpenAI-compatible LLM   │
  │  worlds/perception (crop,  │        │  (vLLM / OpenRouter /    │
  │    SAM adapter)            │        │   DashScope)             │
  └────────────────────────────┘        └──────────────────────────┘
```

Wiring (`.env.example`): `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` is the
reasoning endpoint (may be a comma-list; warmup primes each);
`SAM_VIDEO_SERVER_URL` points at the runtime per-frame adapter
(`worlds/perception/sam3_1_video_adapter.py`) — the only SAM URL read on the
citynav path. `SAM_SERVER_URL` is reserved: the compiler's still-image SAM path
is an unwired stub here. The SAM service is `serving/sam/server.py` wrapping the
engine `serving/sam/sam3_1_engine.py`.

---

## 2. Paper concept → code

| Paper concept | Code |
| --- | --- |
| Structured World State (SWS) graph G=(O,E) | `worlds/sws/graph/model.py` (`ObjectGraph`, `MapObject`, `SpatialEdge`) |
| Node provenance: prior / prior-confirmed / runtime | `worlds/sws/graph/provenance.py` |
| OSM-prior seeding + runtime detection merge | `worlds/sws/graph/runtime.py`, `worlds/sws/ingest/`, bake `worlds/bench/bake_citynav_features.py` |
| Reasoner, Interpret-Ground-Ask loop | `worlds/search/reasoning/reasoner_loop.py` (`run_stage1`, `run_stages_2_3`) + `reasoner_agent.py` |
| Stage prompts (INTEL / TOOLS / TOUR PLAN packets) | `worlds/search/reasoning/stage_prompts.py` |
| Find / Inspect (read-only tools) | `worlds/search/llm/tools.py` — `search_features` / `get_feature_context` |
| Question forest → validated interfaces | `worlds/search/reasoning/validators.py` |
| Cross-reasoner concept union | `worlds/search/reasoning/concept_union.py` |
| Tour synthesis | `worlds/search/reasoning/tour_synth.py` |
| Set-cover stop selection (CP-SAT + greedy) | `worlds/perception/viewpoint/planner.py` |
| Open-path TSP stop ordering | `worlds/search/reasoning/tour_synth.py::shortest_hamiltonian_path` |
| Viewpoint resolution (contract κ) | `worlds/perception/viewpoint/` (`orthographic.py`, `dispatcher.py`) |
| Examiner | `worlds/search/reasoning/examiner_agent.py` (`score_one_candidate_vlm`), invoked from `worlds/search/search_loop.py` |
| Cross-pollinate (LLM-free evidence reuse) | `worlds/search/reasoning/cross_pollinate.py` |
| Judge | `worlds/search/reasoning/judge.py`, entered via `SearchLoop.judge_tour_end` (`worlds/search/search_loop.py`) |
| SAM 3.1 detection (runtime adapter + serving) | `worlds/perception/sam3_1_video_adapter.py`, `serving/sam/` |
| citynav_native nadir crop | `worlds/perception/citynav_native/`, `worlds/perception/observation.py`, `geolocate.py` |
| 6-action contract + discrete executor | `worlds/bench/action_snap.py` + `worlds/bench/flight_model.py` |
| Metrics (NE / SR / OSR; Anderson SPL under `spl_pos`) | `worlds/bench/eval.py` |

---

## 3. What the code calls things

Only the identifiers you actually meet in filenames or code, mapped to the
paper term.

| Code identifier | Paper term |
| --- | --- |
| `worlds/search/search_loop.py::SearchLoop` | the per-episode tour sweep loop |
| `grader_agent.py::GraderAgent` | reused as the Examiner's LLM tool-loop transport (see note) |
| `_phase_grade` / `plan_quality` in `compiler.py` | pre-flight plan-quality grade (5-level ordinal), distinct from the Examiner |
| `compactor.py` | transcript compaction (token-budget summary), NOT the paper's "Compactor" |
| `stage2_keep_m` | keep-first-3 (return once 3 Reasoners finish) |
| `n_reasoners` / `REASONER_COUNT` | K parallel Reasoners |
| `receipt` (Stage-2b commit) | grounded hypothesis binding referents to graph nodes |
| `compliant_parallel` | the benchmark path: parallel sweep for compute, then discrete-action replay |
| `detected_<N>` / `RUNTIME` node | a graph node created by runtime SAM detection |
| `_VERIFIER_*` / `*ADJUDICATOR*` env names | internal role names for Examiner / Judge (see §5 skew) |

The Examiner and the plan-quality Grader are distinct components that share one
class: `examiner_agent.py` borrows `GraderAgent` only as an LLM tool-loop
transport, with its system prompt overridden.

---

## 4. Following one episode in the source

The pipeline in source order — this is also the reading order:

1. `worlds/bench/cli.py::main` — CLI entry; loads config, builds the compiler,
   calls `_dispatch_one`.
2. `worlds/bench/run_citynav.py::_dispatch_one` — loads episode assets and
   drives the three stages (module docstring is the overview).
3. `worlds/search/reasoning/compiler.py::WorldsCompiler.compile` — pre-flight
   grounding: fans out K Reasoners, unions concepts, grades, synthesises the tour.
4. `reasoner_loop.py::run_stage1` + `run_stages_2_3` — the Interpret-Ground-Ask
   loop each Reasoner runs (prompts in `stage_prompts.py`).
5. `tour_synth.py` + `perception/viewpoint/planner.py` — question forest →
   sensing tour: set-cover selection, TSP ordering, per-stop pose resolution.
6. `worlds/search/search_loop.py::SearchLoop` — the per-stop sweep: render + SAM
   paint the graph, Examiner fan-out (`score_one_candidate_vlm`), per-stop
   Reasoner rounds, `cross_pollinate.py` evidence reuse.
7. `SearchLoop.judge_tour_end` → `judge.py` — commits the target or requests a
   second pass.
8. `run_citynav.py::_synthesize_compliant_trajectory` — replays the tour as a
   discrete 6-action flight, then `worlds/bench/eval.py` scores it.

---

## 5. Configuration

`configs/citynav.yaml` is the shipped benchmark profile. `run_citynav.py` is
YAML-authoritative: it fails loudly on missing required keys
(`_REQUIRED_SETUP_FIELDS`, `_REQUIRED_ENSEMBLE_KEYS`) and rejects any
`observation_backend` ≠ `citynav_native`, `planner` ≠ `tour`, or
`compliant_parallel: false`. For any specific numeric value, read the yaml — it
is not restated here.

Several consumers read env vars directly, so `_export_yaml_env` translates
opaque yaml keys to env names at load; shell / `.env` overrides win
(`os.environ.setdefault`). The rows below exist because the env name is not
obvious from the yaml key or does something non-local:

| YAML key | Env var | What it does |
| --- | --- | --- |
| `ensemble.n_reasoners` | `REASONER_COUNT` | K |
| `ensemble.stage2_keep_m` | `SEARCH_STAGE2_KEEP_M` | keep-first-3 |
| `agent_max_tool_turns_per_stop` | `SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP` | per-stop Reasoner tool-turn cap |
| `compact.examiner_budget` | `SEARCH_COMPACT_VERIFIER_BUDGET` | name skew: `examiner_*` → `*VERIFIER*` |
| `runtime_examiner_max_concurrent` | `SEARCH_VERIFIER_MAX_CONCURRENT` | name skew: `examiner` → `VERIFIER` |
| `judge_max_extensions` | `SEARCH_ADJUDICATOR_MAX_EXTENSIONS` | name skew: `judge` → `ADJUDICATOR` |

The `examiner`→`VERIFIER` / `judge`→`ADJUDICATOR` skews are wiring facts: the
yaml uses the paper-facing name, the env var the code's internal role name.

---

## 6. Workdir handoff

`SEARCH_COMPILE_WORKDIR` names the per-episode compile-artefact tree. The
compiler writes under `<workdir>/compile/turn_<step_idx:04d>/`
(`worlds/search/reasoning/workdir.py`); `worlds/bench/feature_tour.py` reads it
back (`from_env_workdir`).

* **`finalized/r{i}.json`** — one per Reasoner (`program`, `receipt`,
  `questions`, `tour_plan_observations`, …); the executor rebuilds candidate
  `cityref_*` anchors from `program.layers[].source`.
* **`tour.json`** — the synthesised waypoint plan (per-stop pose / view intent),
  written by `tour_synth.write_tour_json`, read by `read_tour_json`.
* **`candidates.json`** — optional ranked-prior sidecar (`mask_id` → `prob`);
  when absent, candidates are derived from the anchors in `finalized/*.json`.
