# WORLDS code map

*Structured World-State Reasoning for Agentic Robotic Search*
([arXiv:2609.23841](https://arxiv.org/abs/2609.23841)) is the reference for the
method. This document maps the paper's concepts onto the code, tells you what
the code calls things, and shows how to trace one episode through the source.

The paper's model is Inkling-Small-NVFP4
(`thinkingmachines/Inkling-Small-NVFP4`), served as `inkling-small`, the
configs' `llm_model` label; the segmenter is SAM 3.1 (`facebook/sam3.1`).
`worlds/llm/model_cards.py` holds each served model's tokenizer and sampling
envelope.

---

## 1. Where things run

Three processes. `worlds-bench` drives an episode and loads no model
in-process, so it runs anywhere (CPU or GPU); it calls two HTTP servers: a
SAM 3.1 segmentation server (needs a GPU) and any OpenAI-compatible LLM
endpoint. The CityNav observation is upstream's own view square (`side =
2*(altitude - GROUND_LEVEL[map])`, corners `[FL, FR, BR, BL]`), pinned against
values captured from upstream's cropclient in
[`tests/test_ortho_observation_geometry.py`](../tests/test_ortho_observation_geometry.py),
and cropped from the hole-free 0.1 m/px ortho.

```
  ┌────────────────────────────┐  HTTP  ┌──────────────────────────┐
  │     worlds-bench process   │◄──────►│   SAM 3.1 server (GPU)   │
  │  worlds/bench   (episode   │        │   serving/sam_server.py  │
  │    loop, eval, flight)     │        │   facebook/sam3.1        │
  │  worlds/search  (Reasoners,│        └──────────────────────────┘
  │    Examiner, Judge, tour)  │  HTTP  ┌──────────────────────────┐
  │  worlds/sws     (graph)    │◄──────►│  OpenAI-compatible LLM   │
  │  worlds/perception (ortho, │        │  (sglang, or a hosted    │
  │    SAM client)             │        │   endpoint)              │
  │  benchmarks/citynav (rows, │        └──────────────────────────┘
  │    manifest, readers)      │
  └────────────────────────────┘
```

Wiring (`.env.example`): `SEARCH_REASONER_URL` and `LLM_API_KEY` name the
reasoning endpoint, one URL (the serve load-balances its own replicas). The SERVED
MODEL is discovered from `/v1/models` at startup
(`worlds/llm/endpoint_spec.py`), so the config's `llm_model` is a card label
and two sites serving one set of weights under different names both run.
`SAM_SERVER_URL` is the perception plane, a comma-list of replicas; the SAM
service is `serving/sam_server.py`, started with
`python -m serving.serve sam --port 8772` ([`serving/README.md`](../serving/README.md)).

---

## 2. Paper concept → code

| Paper concept | Code |
| --- | --- |
| Structured World State (SWS) graph G=(O,E) | `worlds/sws/graph/model.py` (`ObjectGraph`, `MapObject`, `SpatialEdge`) |
| Node provenance: prior / prior-confirmed / runtime | `worlds/sws/graph/provenance.py` |
| OSM-prior seeding + runtime detection merge | `worlds/sws/graph/runtime.py`, bake `worlds/bench/bake_osm_tiles.py` |
| Reasoner, Interpret-Ground-Ask loop | `worlds/search/reasoning/reasoner_loop.py` (`run_stage1`, `run_stages_2_3`) + `reasoner_agent.py` |
| Stage prompts (INTEL / TOOLS / TOUR PLAN packets) | `worlds/search/reasoning/stage_prompts.py` |
| Find / Inspect (read-only tools) | `worlds/search/llm/tools.py`: `search_features` / `get_feature_context` |
| Ask: view requests → tour plans | `worlds/search/reasoning/receipt_to_plan.py::plans_from_tour_plans`; protocol repair in `repair.py` |
| Cross-reasoner concept union | `worlds/search/reasoning/concept_union.py` |
| Tour synthesis | `worlds/search/reasoning/tour_synth.py` |
| Set-cover stop selection (CP-SAT + greedy) | `worlds/perception/viewpoint/planner.py` |
| Open-path TSP stop ordering | `worlds/search/reasoning/tour_synth.py::shortest_hamiltonian_path` |
| Viewpoint resolution (contract κ) | `worlds/perception/viewpoint/` (`orthographic.py`, `dispatcher.py`) |
| Examiner | `worlds/search/reasoning/examiner_agent.py` (`score_one_candidate_vlm`), invoked from `worlds/search/search_loop.py` |
| Cross-pollinate (LLM-free evidence reuse) | `worlds/search/reasoning/cross_pollinate.py` |
| Judge | `worlds/search/reasoning/judge.py`, entered via `SearchLoop.judge_tour_end` (`worlds/search/search_loop.py`) |
| SAM 3.1 detection (SAHI-tiled client + serving) | `worlds/perception/sam/detect_client.py`, `worlds/perception/sam/engine.py` |
| Ortho nadir crop | `worlds/perception/ortho/`, `worlds/perception/observation.py`, `geolocate.py` |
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
| `_phase_grade` in `compiler.py` (`plan_quality` in `grader_agent.py`) | pre-flight plan-quality grade (5-level ordinal), distinct from the Examiner |
| `compactor.py` | transcript compaction to the call site's token budget, in the two modes `SEARCH_COMPACT_MODE` picks (`summarize`, the default, one LLM-summary call; `deterministic`, a shed-and-re-estimate ladder with no model call) |
| `n_launch` / `SEARCH_N_LAUNCH` | L, the Reasoners launched |
| `stage2_keep_m` | M, the first valid plans retained (the control launches 5 and keeps 3) |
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

The pipeline in source order (this is also the reading order):

1. `worlds/bench/cli.py::main`: CLI entry; loads config, builds the compiler,
   calls `_dispatch_one`.
2. `worlds/bench/run_citynav.py::_dispatch_one`: loads episode assets and
   drives the three stages (module docstring is the overview).
3. `worlds/search/reasoning/compiler.py::WorldsCompiler.compile`: pre-flight
   grounding: fans out K Reasoners, unions concepts, grades, synthesises the tour.
4. `reasoner_loop.py::run_stage1` + `run_stages_2_3`: the Interpret-Ground-Ask
   loop each Reasoner runs (prompts in `stage_prompts.py`).
5. `tour_synth.py` + `perception/viewpoint/planner.py`: question forest →
   sensing tour: set-cover selection, TSP ordering, per-stop pose resolution.
6. `worlds/search/search_loop.py::SearchLoop`: the per-stop sweep: render + SAM
   paint the graph, Examiner fan-out (`score_one_candidate_vlm`), per-stop
   Reasoner rounds, `cross_pollinate.py` evidence reuse.
7. `SearchLoop.judge_tour_end` → `judge.py`: commits the target or requests a
   second pass.
8. `run_citynav.py::_synthesize_compliant_trajectory`: replays the tour as a
   discrete 6-action flight, then `worlds/bench/eval.py` scores it.

---

## 5. Configuration

`configs/citynav.yaml` is the shipped benchmark profile. `run_citynav.py` is
YAML-authoritative: it fails loudly on missing required keys
(`_REQUIRED_SETUP_FIELDS`, `_REQUIRED_ENSEMBLE_KEYS`) and rejects any
`observation_backend` ≠ `ortho`, `planner` ≠ `tour`, or
`compliant_parallel: false`. For any specific numeric value, read the yaml; it
is not restated here.

Several consumers read env vars directly, so `_export_yaml_env` translates
opaque yaml keys to env names at load; shell / `.env` overrides win
(`os.environ.setdefault`). The rows below exist because the env name is not
obvious from the yaml key or does something non-local:

| YAML key | Env var | What it does |
| --- | --- | --- |
| `ensemble.n_reasoners` | `REASONER_COUNT` | K |
| `ensemble.n_launch` | `SEARCH_N_LAUNCH` | L |
| `ensemble.stage2_keep_m` | `SEARCH_STAGE2_KEEP_M` | M |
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

* **`finalized/r{i}.json`**: one per Reasoner (`program`, `receipt`,
  `questions`, `tour_plan_observations`, …); the executor rebuilds candidate
  `cityref_*` anchors from `program.layers[].source`.
* **`tour.json`**: the synthesised waypoint plan (per-stop pose / view intent),
  written by `tour_synth.write_tour_json`, read by `read_tour_json`.
* **`candidates.json`**: optional ranked-prior sidecar (`mask_id` → `prob`);
  when absent, candidates are derived from the anchors in `finalized/*.json`.

Beside the compile tree, `<workdir>/flight/llm/transcript.jsonl` is the
exact-I/O flight log `worlds/llm/http.py` appends for every LLM call
(Reasoner, Examiner, Judge, compactor): a `request` record before the POST
(the thread's message delta, image parts as sha refs, params deduplicated by
sha) and a `response` record after it, so every call an episode made can be
read back exactly.

---

## 7. A second method under the same harness

The benchmark number is a property of the harness as much as of the method,
so a comparison holds the harness fixed and swaps the policy. These parts
stay byte-identical for every method the tree evaluates:

| Fixed part | Where |
| --- | --- |
| Episode loop, selection, resume, rows | `worlds/bench/cli.py` → `run_citynav._run_episode` |
| Observation: the hole-free ortho over upstream's view square | `worlds/perception/observation.py::crop_observation` |
| Prior: the OSM tags-only bake | `tiles/citynav_2m_osmv3_v1` (`paths.TILES_DIR`) |
| Flight: the six-action replay, every stop the reasoner saw and then the commit leg | `worlds/bench/flight_model.py`, `run_citynav._synthesize_compliant_trajectory` |
| Budget | `configs/citynav.yaml` (200 actions), `configs/citynav_100.yaml` beside it |
| Scoring: the 20 m ring on the drone's final replay pose | `benchmarks/citynav/eval.py::score_arrival` |
| Readers and pairing | `benchmarks/citynav/analysis/{run_report,ab_report}.py` |

The policy seam is what runs between "episode loaded" and "stops flown,
target committed": here `WorldsCompiler.compile` (the K Reasoners and the
tour) and `SearchLoop` (the Examiner, the Judge, the commit). A second
method fills that seam and nothing else; its rows land in the same row
format and pair against this method's run episode by episode (`ab_report`). `configs/*.yaml`
name the method with `policy:` (`worlds`, or a package under `baselines/`),
and `baselines/README.md` carries the two ports, GeoNav and ViSA, with every
substitution each makes for this substrate.

---

## 8. The same method flown by a vehicle

The bench computes over teleported stops and replays a legal trajectory
afterwards (§7's "Flight" row). A flight is the other way round: a vehicle
flies to each stop, the harness observes where it actually is, and the
mission stays open across the stops, the operator's revisions and the
commit. `benchmarks/flight/` is that executor over the same engine; the
policy seam of §7 is untouched.

| Part | Where |
| --- | --- |
| The mission: compile, one stop at a time, recompile, Judge, commit | `benchmarks/flight/harness.py::FlightHarness` (`start` / `at_stop` / `tasking` / `end`) |
| The observation from a camera frame: the sensor's ground rectangle as the projection corners | `worlds/perception/frame_observation.py::live_observation` |
| Another process as the vehicle (the aircraft's ground station): line-JSON on stdin/stdout | `benchmarks/flight/stdio_server.py` |
| The twin: a kinematic vehicle over the ortho, a revision landing mid-leg, a recorded sortie's frames | `benchmarks/flight/twin.py` |
| The campus missions (the paper's three field tasks are missions 2 to 4) and a mid-flight revision of mission 1 | `benchmarks/stanford/paper_flights.json`, `paths.LOCAL_SPLITS["stanford_paper"]` |
| The campus twin in this tree's tile schema (its prior and ortho are not distributed) | `scripts/bake_stanford.sh` → `tiles/stanford_v1`, `configs/stanford.yaml` |
| The red-SUV fixture: a car parked in the twin for mission 4 | `benchmarks/flight/prop.py` |
| The prompt check: an instruction read against the bake before it is flown | `benchmarks/flight/prompt_check.py` |

What differs from the bench, on purpose: the Examiner reads the marked
frame of the stop it verifies (`advance_at_stop_prep(..., frame_idx=k)`), the
segmenter's concept union grows with each compile instead of freezing after
the first, and a revised instruction recompiles from the vehicle's pose and
replaces the tour. Rows land through `record.write_attempt` under one
`run_manifest.json` per out root, so `run_report` reads a flight as it reads
a bench run; `metrics.ended_by` and `metrics.turns` say how the mission
closed and how many operator turns it took.
