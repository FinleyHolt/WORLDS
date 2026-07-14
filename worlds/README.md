# WORLDS Architecture

WORLDS is the system behind *Structured World-State Reasoning for Agentic
Robotic Search* (CoRL 2026). On the CityNav `test_unseen` split — all 5,311
episodes — it reaches **SR 45.28%** (prior best ViSA 36.11%), with OSR 64.4%,
SPL 42.3, NE 37.4 m, at a 20 m success radius under 2D scoring. The
offline OSM-prior-only ablation holds SR 44.1%.

The SPL 42.3 figure is the Anderson SPL over the flown path
(`worlds/bench/eval.py::spl_pos_from_path`), which the native scorer emits
under the key `spl_pos`. The upstream cropclient ships no SPL, so the
byte-faithful canonical `SPL` key stays `null` in every record and the summary
— the paper-comparable value is `spl_pos`, not `SPL`. See §2c.

This document is the single deep reference for the codebase: what the system
does, how the paper's concepts map onto the modules, and which numbers are
frozen. It describes the current tree — every claim here is true of the code
as shipped.

A note on model naming, reconciled once so it never surprises you again:

* **SAM 3 / SAM 3.1.** In prose that cites the paper the segmenter is *SAM 3*.
  Every concrete artifact — model id, weights repo, env var, engine file — is
  *SAM 3.1* / `facebook/sam3.1`. The paper reports on the SAM 3 family; the
  shipped checkpoint is `facebook/sam3.1`.
* **Qwen3.6-35B-A3B** (MoE, 3B active) has three legitimate spellings, each in
  its own place: `Qwen3.6-35B-A3B` in prose; `qwen/qwen3.6-35b-a3b` as the
  `LLM_MODEL` wire id for OpenRouter; `qwen36-35b-a3b` as the yaml `llm_model`
  and the self-host served-model-name. `worlds/llm/tokenizer.py` maps both wire
  spellings to `Qwen/Qwen3.6-35B-A3B` for tokenisation.

---

## 1. Components and hosts

WORLDS has three moving parts. The `worlds-bench` process orchestrates an
episode by calling two servers over HTTP: a SAM 3.1 segmentation server and any
OpenAI-compatible LLM endpoint. `worlds-bench` loads no model itself, so it is
light on compute and runs anywhere — the same box as the SAM server, or a
separate machine, CPU or GPU. Only the SAM server needs a GPU.

```
  ┌────────────────────────────┐        ┌──────────────────────────┐
  │     worlds-bench process   │  HTTP  │   SAM 3.1 server (GPU)   │
  │     (any host, no model    │◄──────►│   serving/sam/           │
  │      loaded in-process)    │        │   facebook/sam3.1        │
  │  worlds/bench   (episode   │        │   (vision encoder +      │
  │    loop, eval, flight)     │        │    concept decoders)     │
  │  worlds/search  (K         │        └──────────────────────────┘
  │    Reasoners, Examiner,    │
  │    Judge, tour synth)      │  HTTP  ┌──────────────────────────┐
  │  worlds/sws     (graph)    │◄──────►│  OpenAI-compatible LLM   │
  │  worlds/perception         │        │  endpoint (vLLM /        │
  │    (crop, SAM adapter)     │        │  OpenRouter / DashScope) │
  └────────────────────────────┘        │  Qwen3.6-35B-A3B         │
                                         └──────────────────────────┘
```

The CityNav observation + rasterizer run upstream's own code from the pinned
`third_party/citynav` submodule. Its URL is a pin-availability fork of
[`water-cookie/citynav`](https://github.com/water-cookie/citynav) carrying a
small, enumerated set of path/rasterizer patches; the byte-faithful observation
warp (`cropclient.py`) is verified untouched against the mirror commit. Full
patch inventory: [`VENDOR.md`](../worlds/perception/citynav_native/VENDOR.md).

Wiring (`.env.example`):

* `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` — the reasoning LLM (Reasoner,
  Examiner, Judge). `LLM_BASE_URL` may be a comma-list of endpoints; the warmup
  primes each. Self-host reference: vLLM 0.21, TP=2, FP8, prefix caching.
* `SAM_VIDEO_SERVER_URL` — the runtime per-frame SAM adapter
  (`worlds/perception/sam3_1_video_adapter.py`). This is the only SAM URL read
  from the environment on the citynav benchmark path.
* `SAM_SERVER_URL` — reserved/inactive. The compiler's still-image SAM path
  (`_run_sam_for_concept`) is an unwired stub on the citynav path, so no shipped
  code reads this variable today.

The SAM service (`serving/sam/server.py`) is a thin HTTP wrapper around the
production engine (`serving/sam/sam3_1_engine.py`): `facebook/sam3.1`, bf16
autocast over fp32 master weights, stateless single-image mode, score
threshold 0.3, min area 32 px, max 64 detections per image, 1008×1008 input.

---

## 2. Pipeline (per episode)

The per-episode machinery lives in `worlds/bench/run_citynav.py` (read its
module docstring). Each episode runs three stages.

### 2a. Pre-flight compile

`WorldsCompiler.compile()` (`worlds/search/reasoning/compiler.py`) grounds the
operator instruction against the prebaked Structured World State (SWS) graph
before the drone moves.

1. **K Reasoners, Interpret-Ground-Ask.** K=5 parallel Reasoners each run the
   three-stage loop (`worlds/search/reasoning/reasoner_loop.py`, over
   `reasoner_agent.py`). Stage 1 is one structured-output call producing a
   rough plan plus the SAM noun-phrases this Reasoner wants segmented. Between
   stages the compiler unions those concepts (`concept_union.py`,
   deterministic case-fold + whitespace dedup — no pre-flight SAM pass in the
   citynav path), then Stages 2a/2b iterate read-only tool queries against the
   one provenance-tagged SWS graph until the Reasoner signals `done_querying`,
   commit a structured **receipt**, and emit a tour plan with a **question
   forest** (leaf / And / Or / WeightedAnd nodes) plus per-observation view
   intents. There is no LLM critic; *critic* is a verification role, not a
   separate agent.
2. **keep-first-3.** The compiler races Stages 2/3 and returns as soon as 3
   Reasoners finish (`stage2_keep_m`, `SEARCH_STAGE2_KEEP_M`).
3. **Deterministic validators** (`validators.py`) police every structured
   interface the Reasoners commit.
4. **Tour synthesis** (`tour_synth.py`). `is_reasoner_plan_broken` drops any
   Reasoner whose question tree reaches no leaf with a non-empty referent;
   `dedup_and_aggregate` collapses surviving observations onto unique stops;
   per-stop poses are resolved through the viewpoint picker
   (`perception/viewpoint/planner.py` + dispatcher). Stop **selection** is a
   set-cover — OR-Tools CP-SAT with `add_circuit`, 5 s timeout, greedy weighted
   set-cover fallback on INFEASIBLE / import failure / timeout. Stop
   **ordering** is an open-path TSP (`shortest_hamiltonian_path`): exact
   brute-force for ≤11 stops, Held-Karp DP for 12–20, nearest-neighbour + 2-opt
   above 20.

### 2b. Compliant-parallel sweep (Phase A/B/C/D)

`_synthesize_compliant_trajectory` and the Phase A–D sweep visit every tour
stop. The four phases, defined once here:

* **Phase A — render + SAM + paint.** Render the citynav_native nadir crop for
  the stop, run SAM 3.1 on it, and paint the detections into the SWS graph as
  runtime nodes. Perception ALONE writes the graph.
* **Phase B — Examiner fan-out.** The per-leaf multimodal Examiner
  (`examiner_agent.py`, invoked from `search_loop.py` via `score_one_candidate_vlm`)
  verifies each (object, predicate) once, returning Pass / Fail / Unknown + a
  confidence. It reuses the `GraderAgent` class (`grader_agent.py`) purely as its
  LLM tool-loop transport, with the system prompt overridden to
  `_VERIFIER_SYSTEM_PROMPT` — it is not the pre-flight Grader (§3).
* **Phase C — per-stop Reasoner rounds.** Each alive Reasoner re-ranks its
  candidate list on a 5-level ordinal scale
  (`strongly_supports` … `strongly_contradicts`), ≤6 tool turns per stop
  (`SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP`). An LLM-free **cross-pollinate**
  sweep (`cross_pollinate.py`) reuses geometric / SAM evidence across leaves
  and stops so the same tool call need not be re-issued.
* **Phase D — Judge.** At tour exhaustion the Judge (`judge.py`, entered via
  `SearchLoop.judge_tour_end`) reads every alive Reasoner's last ranked list,
  the Examiner verdict archive, and the runtime graph, and either
  `SubmitFinalTarget` or `RequestSecondPass` (a free-form viewpoint extension,
  at most 2 extensions; on failure it falls back to a deterministic ranking).

The sweep is COMPUTE: it decides which candidate to commit but does not itself
produce the scored trajectory.

### 2c. Compliant replay + scoring

`_synthesize_compliant_trajectory` replays the immutable tour plus the
committed transit as a discrete 6-action flight under the CityNav
~100-action budget, producing the submittable `state.visited_xy` and the two
scored poses: `final_pos_xy` (= `state.pose_xy`, the drone's final stop pose)
and the scorer's `pred_xy` argument (the committed predicted goal,
`snap.confirmed_target_xy`). The six actions
(`worlds/bench/action_snap.py`, executed by
`worlds/bench/flight_model.py::DiscreteFlightSimulator`) are
`move_forward 5 m`, `turn_left 30°`, `turn_right 30°`, `ascend 2 m`,
`descend 2 m`, `stop`. `worlds/bench/eval.py::score_goal_prediction_citynav_native` scores against the
ground-truth target: NE / SR / OSR, 2D over (x, y). The canonical `SR`/`NE`/`OSR`
keys mirror the `pos_to_goal` family — the drone's final stop pose `final_pos_xy`
vs target, SR = ‖final_pos_xy − target_xy‖ ≤ 20 m — while the `pred_xy` argument
(the committed predicted goal) drives the separate non-canonical `*_pred_to_goal`
family. The byte-faithful canonical `SPL` key is
emitted as `null` (upstream ships no SPL); the paper-comparable Anderson SPL
over the flown path is emitted under a separate `spl_pos` key
(`spl_pos_from_path`). Scored rows carry the `eval_protocol` stamp
`citynav_native_upstream_2406.14240`.

Prereqs: CityNav data fetched + baked (`scripts/fetch_upstream.sh`,
`scripts/bake_data.sh`), a vision LLM endpoint, and the SAM service.

---

## 3. Paper concept → code map

Every row is verified against the tree.

| Paper concept | Code |
| --- | --- |
| Structured World State (SWS) graph G=(O,E) | `worlds/sws/graph/model.py` (`ObjectGraph`, `MapObject`, `SpatialEdge`) |
| Node provenance: prior / prior-confirmed / runtime | `worlds/sws/graph/provenance.py` (`PRIOR`, `PRIOR_CONFIRMED`, `RUNTIME`) |
| OSM-prior seeding + runtime detection merge | `worlds/sws/graph/runtime.py`, `worlds/sws/ingest/`, bake `worlds/bench/bake_citynav_features.py` |
| Reasoner (actor), Interpret-Ground-Ask loop | `worlds/search/reasoning/reasoner_loop.py` + `reasoner_agent.py` |
| Stage 1 / 2 / 2b stage prompts | `worlds/search/reasoning/stage_prompts.py` (INTEL / TOOLS / TOUR PLAN packets) |
| Find / Inspect (read-only tools) | `worlds/search/llm/tools.py` — `search_features` / `get_feature_context` |
| Cross-reasoner concept union | `worlds/search/reasoning/concept_union.py` |
| Question forest → validated interfaces | `worlds/search/reasoning/validators.py` |
| Plan-quality Grader (pre-flight, 5-level ordinal) | `worlds/search/reasoning/grader_agent.py`, gated via `compiler._phase_grade` |
| Examiner (verifier / leaf scorer) | `worlds/search/reasoning/examiner_agent.py`, invoked from `search_loop.py` via `score_one_candidate_vlm` (reuses the `GraderAgent` class as transport) |
| Cross-pollinate (LLM-free evidence reuse) | `worlds/search/reasoning/cross_pollinate.py` |
| Judge (adjudicator) | `worlds/search/reasoning/judge.py`, entered via `SearchLoop.judge_tour_end` (`worlds/search/search_loop.py`) |
| Set-cover stop selection (CP-SAT + greedy) | `worlds/perception/viewpoint/planner.py` |
| Viewpoint resolution (contract κ) | `worlds/perception/viewpoint/` (`orthographic.py` for citynav_native, `dispatcher.py`) |
| Open-path TSP stop ordering | `worlds/search/reasoning/tour_synth.py::shortest_hamiltonian_path` |
| Tour synthesis | `worlds/search/reasoning/tour_synth.py` |
| 6-action contract + discrete executor | `worlds/bench/flight_model.py` + `worlds/bench/action_snap.py` |
| citynav_native nadir crop | `worlds/perception/citynav_native/`, `worlds/perception/observation.py`, `geolocate.py` |
| SAM 3.1 runtime adapter | `worlds/perception/sam3_1_video_adapter.py` |
| SAM 3.1 serving | `serving/sam/server.py` + `serving/sam/sam3_1_engine.py` |
| Metrics (NE / SR / OSR; Anderson SPL under `spl_pos`, canonical `SPL` null) | `worlds/bench/eval.py` |
| Compactor (transcript compaction) | `worlds/search/llm/compactor.py` |

---

## 4. Terminology bridge

The code and the paper use different vocabulary in places. This table bridges
the code jargon a newcomer hits to the paper term.

| Code term | Paper term | One line |
| --- | --- | --- |
| Reasoner / `n_reasoners` / ensemble | actor / K | The K parallel agents that ground the instruction; K = `n_reasoners`. |
| Examiner / verifier / leaf scorer / critic | verifier | Multimodal per-leaf (object, predicate) checker; *critic* is this verification role, not a separate agent. |
| Grader / `plan_quality` / `_phase_grade` | plan-quality grader | Pre-flight 5-level ordinal (excellent/good/adequate/poor/broken) over each Reasoner's finished plan; gates the alive set (`grader_agent.py`). The Examiner reuses its `GraderAgent` class as an LLM tool-loop transport, but is a distinct component (§3). |
| Judge | adjudicator | End-of-tour target commit or second-pass request. |
| compile stage / Compactor (budget table) | pre-flight compile | The paper's budget-table "Compactor" is the deterministic pre-flight compile stage (§2a) — distinct from the code's `compactor.py`. |
| Compactor (`compactor.py`) | transcript compaction | LLM-summary context compression when a prompt exceeds its token budget. |
| receipt | grounded hypothesis | The Stage-2b structured commit binding referents to graph nodes. |
| Stage 1 / 2a / 2b | Interpret-Ground-Ask | Stage 1 = interpret (plan), 2a = ground (tool queries), 2b = ask (question forest + receipt). |
| Phase A / B / C / D | tour-sweep internals | A render+SAM+paint, B Examiner fan-out, C per-stop Reasoner rounds, D Judge. |
| `stage2_keep_m` | keep-first-3 | Return the compile as soon as 3 Reasoners finish Stages 2/3. |
| compliant_parallel | discrete-action replay | The benchmark path: parallel sweep for compute, then replay under the 6-action contract. |
| leaf | question-forest leaf | An atomic (referent, predicate) node in the question forest. |
| anchor | reference feature | A named graph node a binding grounds against. |
| `detected_<N>` | runtime node | A graph node created by runtime SAM detection (provenance = runtime). |
| tour | sensing tour | The ordered stop list synthesised pre-flight. |
| workdir handoff | tour.json / finalized | The compiler writes `tour.json` + `finalized/*.json`; the tour executor reads them. |

---

## 5. Configuration

`configs/citynav.yaml` is the shipped benchmark profile — the exact 45.28% SR
run. Sim setup is YAML-authoritative: `run_citynav.py` fails loudly if a
required key is absent (`_REQUIRED_SETUP_FIELDS`, `_REQUIRED_ENSEMBLE_KEYS`),
and rejects any `observation_backend` other than `citynav_native`, any
`planner` other than `tour`, and `compliant_parallel: false`.

### YAML → env var mapping

Several consumers — the compiler, the Compactor, and
`SearchLoopConfig.from_env` — read env vars directly, so `_export_yaml_env`
translates the opaque YAML keys to env names at config load. Shell / `.env`
overrides always win (`os.environ.setdefault`).

| YAML key | Env var | Note |
| --- | --- | --- |
| `ensemble.n_reasoners` | `REASONER_COUNT` | K |
| `ensemble.n_launch` | `SEARCH_N_LAUNCH` | fan-out width launched |
| `ensemble.stage2_keep_m` | `SEARCH_STAGE2_KEEP_M` | keep-first-3 |
| `ensemble.stage1_deadline_s` | `SEARCH_STAGE1_DEADLINE_S` | |
| `ensemble.stage123_deadline_s` | `SEARCH_STAGE123_DEADLINE_S` | |
| `compact.enable` | `SEARCH_COMPACT_ENABLE` | |
| `compact.stage1_budget` | `SEARCH_COMPACT_STAGE1_BUDGET` | input-token cap |
| `compact.stage2_3_budget` | `SEARCH_COMPACT_STAGE2_3_BUDGET` | |
| `compact.critic_budget` | `SEARCH_COMPACT_CRITIC_BUDGET` | |
| `compact.grader_budget` | `SEARCH_COMPACT_GRADER_BUDGET` | |
| `compact.concept_union_budget` | `SEARCH_COMPACT_CONCEPT_UNION_BUDGET` | |
| `compact.subagent_budget` | `SEARCH_COMPACT_SUBAGENT_BUDGET` | |
| `compact.examiner_budget` | `SEARCH_COMPACT_VERIFIER_BUDGET` | naming skew: `examiner_*` → `*VERIFIER*` |
| `examiner_enabled` | `SEARCH_EXAMINER` | |
| `examiner_jpeg_quality` | `SEARCH_MLLM_JPEG_QUALITY` | |
| `examiner_detail` | `SEARCH_MLLM_DETAIL` | |
| `examiner_timeout_s` | `SEARCH_EXAMINER_TIMEOUT_S` | |
| `runtime_examiner_max_concurrent` | `SEARCH_VERIFIER_MAX_CONCURRENT` | naming skew: `examiner` → `VERIFIER` |
| `agent_max_tool_turns_per_stop` | `SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP` | ≤6 tool turns / stop |
| `judge_max_extensions` | `SEARCH_ADJUDICATOR_MAX_EXTENSIONS` | naming skew: `judge` → `ADJUDICATOR` |

The `examiner_*` → `*VERIFIER*` / `judge_*` → `*ADJUDICATOR*` env-name skews are
a fact of the wiring: the YAML uses the paper-facing name, the env var uses the
code's internal role name.

### Frozen numbers

These reproduce the 45.28% number; do not change them for paper-comparable
runs.

* K = 5 Reasoners, keep-first-3.
* Judge ≤ 2 extensions.
* ≤ 6 tool turns per stop.
* ~100-action budget (`eval_max_timestep 20 × move_iteration 5`).
* 20 m success radius, 2D scoring.
* Start altitude sampled per-episode from [100, 150] m (seeded by episode_id),
  200 m hard ceiling.
* SAM 3.1: 1008×1008 input, score threshold 0.3, min area 32 px, max 64
  detections/step.
* CP-SAT 5 s solver timeout.
* Per-track attribution state machine (`worlds/search/search_loop.py`): switch
  margin δ = 0.2, streak length K = 3, EMA weight α = 0.7.
* Model-input upscale: byte-faithful 224 crop → 1008 (Lanczos); the sensor
  stays 224 (no new ground information).
* eval tag `citynav_native_upstream_2406.14240`.
* Sensor `gimbal_1008_90` — its `description` is patched into the Reasoner /
  Examiner system prompts, so it shapes the prompts that produced the number.

---

## 6. Workdir handoff

`SEARCH_COMPILE_WORKDIR` names the per-episode compile-artefact tree. The
compiler writes under `<workdir>/compile/turn_<step_idx:04d>/` (atomic,
write-only at runtime, `worlds/search/reasoning/workdir.py`); the tour executor
`worlds/bench/feature_tour.py` reads them back (`from_env_workdir`).

* **`finalized/r{i}.json`** — one per-Reasoner finalised dict (`reasoner_id`,
  `program`, `receipt`, `summary`, `parse_tree`, `tour_plan_observations`,
  `questions`, `stage2_receipt`, `error`, `timing_ms`, `elapsed_s`). The executor reconstructs the
  candidate `cityref_*` anchors from each `program.layers[].source`
  (`features:ids=…`).
* **`tour.json`** — the synthesised waypoint plan (per-stop
  `target_fid` / pose / view intent / pose-picker diagnostics); schema owned by
  `tour_synth.write_tour_json`, read back by `read_tour_json`.
* **`candidates.json`** — an optional ranked-prior sidecar. `feature_tour.py`
  reads it (`mask_id` → `prob`) when present to prioritise candidate targets;
  when absent the executor derives the candidate set from the anchors in
  `finalized/*.json`.

---

## 7. Reading order

A first pass through the code, in the order the pipeline runs:

1. **`configs/citynav.yaml`** — the frozen 45.28% profile; every knob the run
   turns is here.
2. **`worlds/bench/run.py`** + **`worlds/bench/run_citynav.py`** (module
   docstring) — the CLI entry point, then the three-stage per-episode loop.
3. **`worlds/search/reasoning/__init__.py`** + **`compiler.py`** — the engine
   overview, then `WorldsCompiler.compile`: where pre-flight grounding orchestrates.
4. **`reasoner_loop.py`** + **`stage_prompts.py`** — the Interpret-Ground-Ask
   loop and the exact INTEL / TOOLS / TOUR PLAN packets the Reasoner sees.
5. **`tour_synth.py`** + **`perception/viewpoint/planner.py`** — question forest
   → sensing tour: set-cover selection, TSP ordering, per-stop pose resolution.
6. **`examiner_agent.py`** + **`judge.py`** — the per-leaf multimodal verifier,
   then the end-of-tour adjudicator that commits the target.
7. **`worlds/sws/graph/model.py`** + **`runtime.py`** — the SWS graph everything
   reasons over: the model, then prior-seeding + runtime-detection merge.
8. **`worlds/bench/eval.py`** — how NE / SR / OSR and the Anderson SPL
   (`spl_pos`) are scored; where the headline number comes from.
