# WORLDS code map

*Structured World-State Reasoning for Agentic Robotic Search*
([arXiv:2609.23841](https://arxiv.org/abs/2609.23841)) is the reference for the
method. This document states the conventions the tree keeps and the choices
its numbers stand on, maps the paper's concepts onto the code, tells you what
the code calls things, and shows how to trace one episode through the source.

The paper's model is Inkling-Small-NVFP4
(`thinkingmachines/Inkling-Small-NVFP4`), served as `inkling-small`, the
configs' `llm_model` label; the segmenter is SAM 3.1 (`facebook/sam3.1`).
`worlds/llm/model_card.py` holds Inkling's tokenizer and sampling envelope;
every call samples under that envelope, whatever alias the endpoint serves.

**Contents.**
[Conventions and load-bearing choices](#conventions-and-load-bearing-choices) ·
[1. Where things run](#1-where-things-run) ·
[2. Paper concept → code](#2-paper-concept--code) ·
[3. Glossary](#3-glossary-the-papers-terms-in-the-code) ·
[4. Following one episode](#4-following-one-episode-in-the-source) ·
[5. Configuration](#5-configuration) ·
[6. What an attempt leaves on disk](#6-what-an-attempt-leaves-on-disk) ·
[7. A second method](#7-a-second-method-under-the-same-harness) ·
[8. Flown by a vehicle](#8-the-same-method-flown-by-a-vehicle)

---

## Conventions and load-bearing choices

**Working in the tree.** Run from the repo root. Three packages ship, as
layers: `worlds` (the method: the Structured World State, the perception
client, the Reasoners, Examiner and Judge, the LLM client), `benchmarks` (the
CityNav and flight harnesses that drive it, and the readers) and `baselines`
(the adapted comparison policies, which fill the CityNav runner's policy
seam). Every import points down: nothing under `worlds/` imports
`benchmarks` or `baselines`, and the runner resolves a baseline by the name
its policy table holds instead of importing it
(`tests/test_the_layers_import_downward.py`). The gate is
`ruff check .` and `pytest`, over the one `tests/` tree. Every `pytest` bakes
two shipped blocks on the CPU and flies one episode end to end on them
against loopback stand-ins for the two endpoints
(`tests/citynav/test_one_episode_flies_end_to_end.py`). With the full bake
at `tiles/citynav_2m_osmv3_v1`, the bake checks run over every block and a
further test checks that all 34 are present; with the split fetched,
`tests/citynav/test_split_is_the_papers.py` also checks it is the paper's. A
number lives in a table beside the reader that derives it.

**What the numbers stand on.** Changing any of these changes what a number
means.

- The method is the paper's. L Reasoners launch and the first M whose tour
  plans reach a grounded question are kept; each runs Interpret, Ground, Ask
  over the Structured World State through two read-only tools,
  `search_features` (Find) and `get_feature_context` (Inspect); a
  deterministic planner compiles their observations (each an object and the
  questions asked of it) into one tour of nadir stops; at each stop the
  Examiner grades every question about an object on that stop's own
  marked frame, PASS/FAIL/UNKNOWN; the Judge commits a graph object or
  requests another pass.
- The commit is a graph object. Below the Judge's answer sit, in order, a
  re-judge constrained to groundable candidates, rank-0 consensus, a ground
  walk, and the pre-flight binding and leaf (§4). Every row stamps
  `commit_path`. There is no nearest-to-pose binding and no candidate cap.
- The prior is OSM tags, verbatim, and nothing else: `tiles/citynav_2m_osmv3`.
  No CityRefer object, name, description or type reaches a bake, a tool or a
  prompt; `objects.json` is the answer key, and
  `tests/citynav/test_prior_is_osm_only.py` keeps it there. Footprint relations are
  baked into the graph's edges and built for runtime detections at upsert;
  distances and bearings come from centroids at tool-call time.
- The sensor is the hole-free ortho at native resolution. The view square is
  upstream's (`side = 2·(altitude − ground)`), resampled to `rgb_upscale_px`;
  SAM 3.1 runs SAHI-tiled at 1008 px. Every frame a model reads is north-up,
  whichever way the vehicle faces (`worlds/perception/frame_observation.py`).
- The budget is 200 primitive actions. The replay flies every stop the
  Reasoners saw, then the commit leg, from upstream's start pose and heading
  (the split row's `trajectory[0]` yaw, so turning to the first stop costs
  actions; the method itself works north-up), and the budget cuts wherever it cuts;
  SR is the 20 m ring on the final replay pose. No budget fact is served to
  the model.
- A failure of the method is a scored zero. A pre-flight abort scores SR, OSR
  and SPL of zero and an exception the method raises lands as a `crashed`
  row; only an infrastructure fault, or a map with no ground truth, leaves
  the denominator.
- Every Reasoner, Examiner and Judge call thinks at the arm's reasoning
  effort and sends no `max_tokens`, so only the serve bounds an answer (at
  most the window less the prompt). The baselines cap a reasoning call at
  40,000 tokens; a compaction call, which only summarizes, thinks at `none`
  and caps at 2,048 tokens. Speed comes from the serving layer.

**Measuring.** Read a run with the canonical readers
(`benchmarks/citynav/analysis/`), never by parsing `episodes.jsonl` by hand.
Every number carries its run manifest, whose contents, identity keys and
prompt-hash rule
[`benchmarks/citynav/analysis/README.md`](../benchmarks/citynav/analysis/README.md#provenance)
states: `run_report` prints `bake: verified` or the number is not
comparable, and a resume under a changed arm or input is refused. A
comparison is paired: both arms run on the same episode selection and
`ab_report` reads them (McNemar, bootstrap CI, and the 2×2 cells: the
episodes only A succeeds on, only B, both, neither).

---

## 1. Where things run

`worlds-bench` drives an episode and loads no model in-process, so it runs on
a CPU. It is a client of two HTTP endpoints you provide; the tree ships no
server for either.

```
  ┌────────────────────────────┐  HTTP  ┌──────────────────────────────┐
  │     worlds-bench process   │◄──────►│  SAM 3.1 segmentation        │
  │  benchmarks/citynav/run    │        │  POST /segment, GET /health  │
  │    (episode loop, replay,  │        └──────────────────────────────┘
  │    scoring, rows, manifest)│  HTTP  ┌──────────────────────────────┐
  │  worlds/search  (Reasoners,│◄──────►│  OpenAI-compatible chat      │
  │    Examiner, Judge, tour)  │        │  GET /v1/models,             │
  │  worlds/sws     (graph)    │        │  POST /v1/chat/completions   │
  │  worlds/perception (ortho, │        └──────────────────────────────┘
  │    SAM client)             │
  │  worlds/llm (chat client)  │
  └────────────────────────────┘
```

| Endpoint | Wiring (`.env.example`) | Client and contract |
| --- | --- | --- |
| Reasoners, Examiner, Judge | `SEARCH_REASONER_URL` (one URL), `LLM_API_KEY` | [`worlds/llm/`](llm/README.md) |
| SAM 3.1 segmentation | `SAM_SERVER_URL`, a comma-list of replicas | [`worlds/perception/`](perception/README.md#the-segmentation-endpoint) |

Discovery (`worlds/llm/endpoint_spec.py`) runs once at startup: the served
model id and context window come off `/v1/models`, every SAM replica answers
`/health`, and anything amiss aborts the run naming the URL. The config's
`llm_model` is therefore a card label, not a wire id.

The CityNav observation is upstream's own view square (`side =
2*(altitude - GROUND_LEVEL[map])`, corners `[FL, FR, BR, BL]`), pinned against
values captured from upstream's cropclient in
[`tests/perception/test_ortho_observation_geometry.py`](../tests/perception/test_ortho_observation_geometry.py),
and cropped from the hole-free 0.1 m/px ortho.

---

## 2. Paper concept → code

| Paper concept | Code |
| --- | --- |
| Structured World State (SWS) graph G=(O,E) | `worlds/sws/graph/model.py` (`ObjectGraph`, `MapObject`, `SpatialEdge`) |
| Node provenance: prior / prior-confirmed / runtime | `worlds/sws/graph/provenance.py` |
| Footprint relations: contains / overlaps / adjacent | `worlds/sws/graph/edge_ops.py`, one rule table for the bake and the runtime upsert |
| OSM-prior seeding + runtime detection merge | `worlds/sws/osm_prior.py` (each OSM row's class); the upserts in `worlds/sws/graph/runtime.py` (merge, insert), over `runtime_match.py` (match by track id, then by footprint IoU within the class or, for a detection with voxels, 3D coverage of a runtime node of its class; never a prior node) and `runtime_edges.py` (the relation update); bake `benchmarks/citynav/bake_osm_tiles.py` |
| Updates from perception: a stop's detections into the graph | `worlds/search/perception_fold.py::fold_stop` |
| Reasoner, Interpret-Ground-Ask loop | `worlds/search/reasoning/reasoner_loop.py` (`run_ground_and_ask`: Ground, then Ask), one module per stage (`interpret.py`, `ground.py`, `ask.py`); the conversation is `reasoner_agent.py`, on the chat turn it shares with the Examiner (`chat_agent.py`) |
| The Reasoner's packets (one per stage, headed "Stage 1 of 3: INTERPRET", "Stage 2 of 3: GROUND", "Stage 3 of 3: ASK"; the stop packet) | `worlds/search/reasoning/packets.py` |
| Find / Inspect (read-only tools) | `worlds/search/llm/tools/` (its `__init__` lists the modules): `find.py::search_features` / `inspect_feature.py::get_feature_context`; `schemas.py` serves them, `dispatch.py::dispatch_tool` runs a call |
| Find's filters: name and tag text, class, provenance, size; spatial relation to anchors | `worlds/search/llm/tools/index.py` (text index, IDF ranking), `fuzzy.py` (fallback), `find.py`; `anchors.py` (relation, radius or direction from each anchor) |
| The eight compass directions every reader reports (a larger row is further north, on every bake) | `worlds/sws/spatial.py` (`COMPASS_8`, `compass_bearing_deg`); the graph file codes a direction by its index there (`worlds/sws/graph/io.py::GRAPH_SCHEMA_VERSION`, 4: a bake at any other version is refused, so re-bake it) |
| A tool turn's dispatch (Find/Inspect calls, repeats, the grounded set) | `worlds/search/reasoning/tool_dispatch.py` (`dispatch_tool_calls`, `GroundToolHistory`) |
| Ask: observations (an object and its questions) → tour plans | the question forest's rule table and the observations cleaner in `worlds/search/reasoning/question_tree.py` (`QUESTION_TREE_RULES`); `receipt_to_plan.py::plans_from_tour_plans` |
| A [Repair] turn for a reply that misses the wire protocol | `worlds/search/reasoning/repair_turns.py` (each site's findings and policy), rendered by `repair.py` |
| Launch L, keep the first M valid plans | `worlds/search/reasoning/race.py::wait_first_m_under_deadline`, raced by `compiler.py::WorldsCompiler._phase_ground_and_ask`; validity is `tour_synth.py::is_reasoner_plan_broken` |
| Cross-reasoner concept union, frozen for the episode | `worlds/search/reasoning/concept_union.py`, `worlds/perception/concepts.py::ReasonerUnionConceptProvider` |
| Tour synthesis | `worlds/search/reasoning/tour_synth.py` |
| Set-cover stop selection (CP-SAT + greedy) | `worlds/perception/viewpoint/planner.py::plan_collective_tour` |
| Open-path TSP stop ordering | `worlds/search/reasoning/tour_synth.py::shortest_hamiltonian_path` |
| Viewpoint resolution (contract κ) | `worlds/perception/viewpoint/orthographic.py` (`pick_viewpoint`, `pick_viewpoint_set`) |
| Examiner | `worlds/search/reasoning/examiner_agent.py` (`score_one_candidate_vlm`, one grading loop `_grade`, on `chat_agent.py`), invoked once per observation at a stop by `worlds/search/examination.py::examine_stop` |
| The Examiner's marked view (Set-of-Marks) | `worlds/perception/examiner_view.py::render_marked_view`; the marks each view carries, `worlds/search/examiner_marks.py` |
| Cross-pollinate (LLM-free evidence reuse) | `worlds/search/reasoning/cross_pollinate.py`, run at each stop by `worlds/search/examination.py::sweep_stop` |
| The Reasoners update evidence and rankings at each stop | `worlds/search/stop_round.py` (`reasoner_round`, `finalize_stop`) |
| Judge | `worlds/search/reasoning/judge.py`, entered via `SearchLoop.judge_tour_end` (`worlds/search/adjudication.py`) |
| Fallback when the Judge names no valid object | `worlds/search/adjudication.py` (§4, "The commit") |
| SAM 3.1 detection (SAHI-tiled client) | `worlds/perception/sam/detect_client.py` |
| Ortho nadir crop | `worlds/perception/ortho/`, `worlds/perception/observation.py`, `geolocate.py` |
| 6-action contract + discrete executor | `benchmarks/citynav/run/action_snap.py` + `benchmarks/citynav/run/flight_model.py` |
| Metrics (NE / SR / OSR; Anderson SPL under `spl_pos`) | `benchmarks/citynav/scoring.py` |

---

## 3. Glossary: the paper's terms in the code

The code names each step after the paper, and so do the served packets
("Stage 1 of 3: INTERPRET", "Stage 2 of 3: GROUND", "Stage 3 of 3: ASK").
The response-format names, `stage1_plan` and `stage2_tour_plan`, are
identifiers older than the paper's names.

| Paper term | Code name | File |
| --- | --- | --- |
| Structured World State (SWS), G = (O, E) | `ObjectGraph`, `MapObject`, `SpatialEdge`; `WorldState` | `worlds/sws/graph/model.py` |
| prior / runtime node | `provenance` `prebaked` / `detected` (a runtime node is `detected_<N>`); prior, prior-confirmed, runtime read off it | `worlds/sws/graph/provenance.py` |
| the class an OSM prior row becomes | `category_of`, `CATEGORIES` | `worlds/sws/osm_prior.py` |
| Find / Inspect | `search_features` / `get_feature_context`, over a `ToolContext`; `dispatch_tool` | `worlds/search/llm/tools/find.py`, `inspect_feature.py`, `context.py`, `dispatch.py` |
| anchors, the reference objects an instruction names | `anchor_feature_id`; `_normalize_anchor_ids`, `_intersect_per_anchor` | `worlds/search/llm/tools/anchors.py` |
| Reasoner | `Reasoner` (one persistent conversation per Reasoner) | `worlds/search/reasoning/reasoner_agent.py` |
| L, the Reasoners launched | `ensemble.launch_l` / `SEARCH_LAUNCH_L`; `WorldsCompiler.launch_l` | `configs/citynav.yaml`, `worlds/search/reasoning/compiler.py` |
| M, the first valid plans retained | `ensemble.keep_m` / `SEARCH_KEEP_M`; `race.wait_first_m_under_deadline` | `compiler.py`, `worlds/search/reasoning/race.py` |
| Interpret | `run_interpret` → `InterpretOutput`; packet `build_intel_packet`, schema `INTERPRET_PLAN_SCHEMA`; the race (`_phase_interpret`) under `interpret_deadline_s` | `worlds/search/reasoning/interpret.py`, `packets.py`, `compiler.py` |
| the concept union, frozen for the episode | `ConceptUnionBuilder`; `ReasonerUnionConceptProvider` | `worlds/search/reasoning/concept_union.py`, `worlds/perception/concepts.py` |
| Ground | `run_ground`, the tool loop until `done_querying`, capped at `MAX_GROUND_TOOL_TURNS`; packet `build_tools_packet` | `worlds/search/reasoning/ground.py`, `tool_dispatch.py`, `packets.py` |
| Ask | `run_ask`, the tour-plan commit (one JSON object: bindings, the question forest, observations; its `tour_plan_receipt`), held to `QUESTION_TREE_RULES` and `clean_observations`; packet `build_tour_plan_packet`, schema `SUBMIT_TOUR_PLAN_SCHEMA` | `worlds/search/reasoning/ask.py`, `question_tree.py`, `packets.py`, `receipt_to_plan.py` |
| the Ground-and-Ask race | `_phase_ground_and_ask` → `_race_ground_and_ask` under `ensemble.ground_and_ask_deadline_s` / `SEARCH_GROUND_AND_ASK_DEADLINE_S` | `compiler.py` |
| a valid plan | not `tour_synth.is_reasoner_plan_broken` (`_phase_broken_filter`) | `worlds/search/reasoning/tour_synth.py`, `compiler.py` |
| tour synthesis: set cover, open path | `plan_collective_tour`; `shortest_hamiltonian_path` | `worlds/perception/viewpoint/planner.py`, `tour_synth.py` |
| a pass; an extension's stops | `run_pass_sweep`'s passes, a `StopRound` each; `extend_tour` → `apply_judge_extension`, `judge_max_extensions` | `benchmarks/citynav/run/pass_sweep.py`, `benchmarks/citynav/run/stop_round.py`, `benchmarks/citynav/run/adjudicate.py`, `worlds/search/feature_tour.py` |
| update G from perception | `fold_stop` (a stop's detections, its prior percepts, its `StopPerception`) | `worlds/search/perception_fold.py` |
| Examiner | `ExaminerAgent`, `score_one_candidate_vlm` | `worlds/search/reasoning/examiner_agent.py` |
| the Examiner at a stop; its views | `examine_stop` (one call per observation); `marked_views` | `worlds/search/examination.py`, `worlds/search/examiner_marks.py` |
| the graph's deterministic checks | the sweep: `sweep_stop` → `cross_pollinate_evidence` | `worlds/search/examination.py`, `worlds/search/reasoning/cross_pollinate.py` |
| the Reasoners update evidence and rankings | the stop round: `advance_reasoner_one_round`, `record_evidence` | `worlds/search/reasoning/stop_round.py` |
| a stop's round, from the loop's side | `pair_with_verdicts`, `reasoner_round` (the stop packet's inputs, the round, its undo), `finalize_stop` (the rankings, the stop's records) | `worlds/search/stop_round.py` |
| Judge; its fallback ladder | `run_judge`; `SearchLoop.judge_tour_end` and the `commit_path` tiers (§4) | `worlds/search/reasoning/judge.py`, `worlds/search/adjudication.py` |
| the per-episode loop; its state | `SearchLoop`; `_State`, `SearchLoopConfig`, `StopPrep`, `StopPerception` | `worlds/search/search_loop.py`, `worlds/search/loop_state.py` |
| arming the Reasoners for the stops; from a recorded compile | `arm_reasoners`; `restore_from_workdir` | `worlds/search/compile_turn.py`; `worlds/search/resume.py` |
| context compaction | `compact.reasoner_budget`, `compact.examiner_budget`, `budget_for` | `worlds/search/llm/compactor.py` |
| contract κ; budget B | `crop_observation`, `snap_to_actions`, `DiscreteFlightSimulator`; `max_steps` | `worlds/perception/observation.py`, `benchmarks/citynav/run/` |
| scoring the reached pose | `synthesize_compliant_trajectory` (the replay), `finish_episode`, `score_goal_prediction_citynav_native` | `benchmarks/citynav/run/replay.py`, `run/finish.py`, `benchmarks/citynav/scoring.py` |

---

## 4. Following one episode in the source

The pipeline in source order (this is also the reading order):

1. `benchmarks/citynav/run/cli.py::main`: selects the episodes, refuses to start while
   any block they fly over is incomplete (`run/block.py::block_asset_problems`
   names each missing or unreadable piece), discovers the endpoints, writes
   `run_manifest.json`, and fans episodes over `--workers`.
2. `benchmarks/citynav/run/episode_runner.py::run_episode`: mints
   the attempt directory, points `SEARCH_COMPILE_WORKDIR` at it, and lands the
   row (`record.write_attempt`).
3. `benchmarks/citynav/run/episode.py::_run_episode` → `_fly_episode`, which
   reads in the order of the paper's Algorithm 1, one module per phase (steps
   4 to 8 below): it loads the block and starts the engine
   (`run/block.py`, `run/episode_setup.py`), hands a baseline policy to
   `baselines/seam.py`, and lands an exception the method raises as a scored
   `crashed` row (`run/finish.py::crashed_rec`); only an
   infrastructure fault re-queues the episode
   (`worlds/search/reasoning/errors.py::is_infra_fault`: a serve that outlasts
   the transport's retries, a CUDA OOM, the host out of memory or disk
   (`MemoryError`, `ENOSPC`, `ESTALE`, `EIO`, `EDQUOT`), a `CompileInfraError`,
   or a `BlockAssetError`, a block whose bake or raster cannot load).
4. `run/preflight.py::preflight_compile` → `SearchLoop.update_compile` →
   `worlds/search/reasoning/compiler.py::WorldsCompiler.compile`:
   pre-flight grounding, one method per stage of Algorithm 1. It launches L
   Reasoners (`_phase_interpret`), unions their concepts
   (`_phase_concept_union`), keeps the first M whose tour plans reach a
   grounded question (`_phase_ground_and_ask`, `_phase_broken_filter`), and
   synthesizes the tour (`_phase_tour_synthesis`). A compile with no valid
   plan aborts before takeoff and scores SR, OSR and SPL of zero. The loop
   then arms every kept Reasoner's conversation, observations and question
   forest for the stops (`worlds/search/compile_turn.py::arm_reasoners`).
5. `interpret.py::run_interpret`, then `reasoner_loop.py::run_ground_and_ask`
   (`ground.py::run_ground`, `ask.py::run_ask`): the Interpret-Ground-Ask loop
   each Reasoner runs (prompts in `packets.py`, repairs in `repair_turns.py`).
6. `tour_synth.py` + `perception/viewpoint/planner.py`: question forest →
   sensing tour: set-cover selection, TSP ordering, per-stop pose resolution.
7. `run/pass_sweep.py::run_pass_sweep`, pass by pass: Phase A
   (`run/perceive.py`) renders each stop's ortho crop, segments it, and folds
   the masks into the graph (`perception_fold.py::fold_stop`). Phases B and C
   (`run/stop_round.py`, a `StopRound` of its own per pass, so a thread that
   outlives its round's deadline can only find that round, closed) run the
   Examiner on each stop's own frame (`SearchLoop.advance_at_stop_prep`
   → `examination.py::examine_stop` → `score_one_candidate_vlm`), the graph's
   deterministic checks of every spatial and class question
   (`examination.py::sweep_stop` → `cross_pollinate.py`, in every arm: a bearing
   and distance between graph centroids on the compass Find reports, and the
   labels of the stop's segmented objects that cover the question's referent)
   and every Reasoner's round at that stop (`advance_at_stop_reasoner_for_rid`
   → `worlds/search/stop_round.py::reasoner_round`).
   For each observation the stop carries (one object and its questions), one
   Examiner call answers every question over that stop's marked views
   (`examiner_marks.py::marked_views`: one per frame the stop's sensor
   rendered that holds marks, at most two, a frame being what the code calls
   a wedge; an ortho crop or a camera frame is one). The
   candidate's own footprint is drawn whenever it falls in the frame (a map
   candidate's map footprint, or a detection's mask from an earlier stop
   when this stop did not segment it again), then the masks on or beside
   it; the call answers from text only when nothing marks the object.
   Phase D (`run/adjudicate.py::judge_pass`) calls the Judge
   (`SearchLoop.judge_tour_end` → `adjudication.py` → `judge.py`), which
   commits, or appends stops over the objects it names (`extend_tour` →
   `worlds/search/feature_tour.py::apply_judge_extension`) for another pass, at most
   `judge_max_extensions` times; a request that names no object the graph
   places adds no stop, and the Judge's forced pass answers it at once, so
   its commit is flown. An appended stop is examined like any other, at the
   pose its frame was rendered from; over an object no Reasoner asked
   about, the Examiner grades the Judge's stated reason for the look
   (the viewpoint's `rationale`) and the instruction.
8. `benchmarks/citynav/run/replay.py::synthesize_compliant_trajectory`: replays every stop in
   tour order, then the commit leg aimed at the committed target, as a
   discrete 6-action flight cut at `max_steps`; `run/finish.py::finish_episode`
   scores it through `benchmarks/citynav/scoring.py`.

### The commit

The Judge commits any graph object with a world position. `judge_tour_end`
(`worlds/search/adjudication.py`) runs the tiers below in order and stamps the one that answered on
`flight/commit_decision.json` as `commit_path`; the row carries it and
`run_report` histograms it beside SR.

| Tier | Runs when | Picks | `commit_path` |
| --- | --- | --- | --- |
| Judge | always | the object the Judge names, if it grounds | `judge` |
| Constrained re-judge | the Judge gives no valid answer, or its object does not ground | the Judge re-run with `target_fid` restricted to the groundable candidates | `<reason>:reasoned_constrained` |
| Rank-0 consensus | the re-judge names nothing groundable | the object most Reasoners rank first (ties: more `strongly_supports` verdicts, then the lower Reasoner id, then the id), if it grounds | `<reason>:rank0_consensus` |
| Ground walk | still nothing | every Reasoner's rank 0, then every rank 1, …, then the objects the Examiner named; the first that grounds | `<reason>:rank0_then_groundwalk` |
| Pre-flight binding | still nothing | the lowest-id Reasoner's first grounded binding candidate, its target binding walked first | `<reason>:preflight_binding` |
| Pre-flight leaf | still nothing | the lowest-id Reasoner's first grounded question-tree leaf referent | `<reason>:preflight_leaf` |

`<reason>` is `judge_unanswered` (the answer stayed unparseable through its
repair turns, the serve refused the request with a 4xx, or the answer named
no terminal its schema offered), `judge_target_fid_ungroundable`, or
`empty_target_fid`. Only the model's failures take the ladder: a
configuration or programming error in the Judge's call (no reasoning effort
configured, no endpoint spec installed) raises, and the episode lands
`crashed`. A Reasoner that recorded no ranking at any stop is read, by the
Judge and by the three tiers below it, at its pre-flight ranking (its target
binding's candidates in order). A pass with no Examiner verdict, no sweep
record and no ranking, pre-flight ones included, goes straight to the
pre-flight tiers and reads `empty_archive_and_no_candidates:<tier>`. When nothing
grounds, the episode records no commitment (`none`); an episode the method
crashed on reads `crash`. A commit the Judge names stands whenever it
grounds. When the sweep ends without a commit,
`run/adjudicate.py::judge_after_replay` calls the Judge once more with its
extensions spent, after the replay, so that commit leaves the scored pose
unchanged; a transport fault in that call is recorded as
`judge_lost_to_transport:none` and the episode is scored, not re-queued.

The paper (§III, Adjudication) summarizes this ladder in three steps: the
re-run under tighter constraints is the constrained re-judge; the candidate
the Reasoners agree on most is rank-0 consensus and the ground walk; the
best-ranked candidate before flight is the two pre-flight tiers.

---

## 5. Configuration

`configs/citynav.yaml` is the control and declares every key an override may
set; a key it leaves out (`descend_to_land`, `perception_resume_mask_cache`,
`flight_model`) keeps `run/config.py::RunConfig`'s default. Every other config
names `base: <path relative to the file>` and holds only the keys its arm
changes, each commented with what the arm is; `run/config.py::resolve_config`
merges an override onto its base key by key (nested blocks included, bases
chaining) and refuses a key the base does not declare, so a file's own keys
are its whole difference from the control. `run/config.py::load_config` is
YAML-authoritative: it fails loudly on missing required keys
(`_REQUIRED_SETUP_FIELDS`, `_REQUIRED_ENSEMBLE_KEYS`) and on unknown ones. The
observation (the ortho crop, north-up), the perception (SAM 3.1, SAHI-tiled),
the tour planner and the discrete six-action executor are the tree's only
ones, so no config key selects them; `WORLDS_TOUR_SOLVER` picks the planner's
solver and is stamped as an arm flag. For any specific numeric value, read
the yaml; it is not restated here.

Several consumers read env vars directly, so `_export_yaml_env` translates
yaml keys to env names at load; shell / `.env` overrides win
(`os.environ.setdefault`). The rows below are the variables that change what
a run does. The manifest stamps each one set as an arm flag
(`run_manifest.ARM_ENV_FLAGS`, and every `SEARCH_COMPACT_*` and
`PERCEPTION_*`), except `SEARCH_EXAMINER_MAX_CONCURRENT`, which only the
config's sha records:

| YAML key | Env var | What it does |
| --- | --- | --- |
| `ensemble.launch_l` | `SEARCH_LAUNCH_L` | L |
| `ensemble.keep_m` | `SEARCH_KEEP_M` | M |
| `ensemble.interpret_deadline_s` | `SEARCH_INTERPRET_DEADLINE_S` | the Interpret race's wall-clock deadline |
| `ensemble.ground_and_ask_deadline_s` | `SEARCH_GROUND_AND_ASK_DEADLINE_S` | the Ground-and-Ask race's wall-clock deadline |
| `agent_max_tool_turns_per_stop` | `SEARCH_AGENT_MAX_TOOL_TURNS_PER_STOP` | per-stop Reasoner tool-turn cap |
| `compact.enable` | `SEARCH_COMPACT_ENABLE` | context compaction on or off |
| `compact.reasoner_budget` | `SEARCH_COMPACT_REASONER_BUDGET` | the input-token budget the Reasoner's transcript compacts at |
| `compact.examiner_budget` | `SEARCH_COMPACT_EXAMINER_BUDGET` | the input-token budget the Examiner's calls compact at |
| `examiner_enabled` | `SEARCH_EXAMINER` | the Examiner ablation (`configs/abl/no_examiner.yaml`) |
| `examiner_timeout_s` | `SEARCH_EXAMINER_TIMEOUT_S` | how long one Examiner call waits for its answer |
| `runtime_examiner_max_concurrent` | `SEARCH_EXAMINER_MAX_CONCURRENT` | Examiner calls in flight per stop |
| `judge_max_extensions` | `SEARCH_JUDGE_MAX_EXTENSIONS` | the Judge's second passes before it must commit |
| `reasoning_effort` | `SEARCH_SAMPLING_REASONING_EFFORT` | the effort every Reasoner, Examiner and Judge call sends (below) |
| | `SEARCH_REASONER_TIMEOUT_S` | how long one Reasoner call waits for its answer (240 s) |
| | `SEARCH_SEED_BASE` | the base each Reasoner's sampling seed is counted from; unset, the clock picks it per compile |
| | `WORLDS_TOUR_SOLVER` | the set-cover solver, `cp_sat` (the default) or `greedy` |
| | `PERCEPTION_MIN_VALID_DEPTH_PIXELS` | the valid depth samples a detection's mask needs before it is projected into the world (16) |

`reasoning_effort` (0.99 in every paper config) is exported as
`SEARCH_SAMPLING_REASONING_EFFORT`, which a shell setting overrides (the
paper's Fig. 3d sweep). Every reasoning call sends it; a call with no effort
raises rather than ride the serve's default.

---

## 6. What an attempt leaves on disk

`--out-dir` is the run root; `SEARCH_COMPILE_WORKDIR` names one attempt's
directory beneath it.

| Path | Written by | Contents |
| --- | --- | --- |
| `run_manifest.json` | `benchmarks/citynav/run_manifest.py` | the run's identity ([what it records](../benchmarks/citynav/analysis/README.md#provenance)) |
| `episodes.jsonl` | `benchmarks/citynav/run/record.py::write_attempt` | one row per attempt |
| `<attempt>/episode.json` | the same | that attempt's row |
| `<attempt>/compile/turn_<NNNN>/finalized/r<i>.json` | `worlds/search/reasoning/workdir.py` | one per Reasoner: its parse tree, receipt, question forest, and tour-plan observations |
| `<attempt>/compile/turn_<NNNN>/race.json` | the same | the turn's Interpret and Ground-and-Ask races: the Reasoners each kept and cancelled, the order they finished in, and why it ended |
| `<attempt>/compile/turn_<NNNN>/tour.json` | `tour_synth.write_tour_json` | the tour, read back by `worlds/search/feature_tour.py::FeatureTour.from_tour_json` |
| `<attempt>/compile/turn_<NNNN>/stop_<NNN>/stop_round.json` | `worlds/search/stop_round.py` | one per stop: its observations with their verdicts and every Reasoner's reply (`agent_replies/r<i>.json` keeps each reply with the packet it answered); `flight/turns/turn_<NNNN>/r<i>/evidence.json` keeps each Reasoner's ranking as it stands |
| `<attempt>/flight/commit_decision.json` | `worlds/search/commit_decision.py` | the commit and its `commit_path`; `flight/judge/extension_<NN>.json` keeps every pass through the Judge |
| `<attempt>/flight/llm/transcript.jsonl` | `worlds/llm/http.py` | every LLM call's exact I/O |
| `<attempt>/run/compliant_trajectory.json` | `benchmarks/citynav/run/replay.py::synthesize_compliant_trajectory` | the replay |

The flight log takes a `request` record before each POST (the thread's
message delta, image parts as sha refs, params deduplicated by sha) and a
`response` record after it, for every Reasoner, Examiner, Judge and
compaction call, so every call an episode made reads back exactly. Read the
rest of the tree with the readers in
[`benchmarks/citynav/analysis/`](../benchmarks/citynav/analysis/README.md).

---

## 7. A second method under the same harness

The benchmark number is a property of the harness as much as of the method,
so a comparison holds the harness fixed and swaps the policy. These parts
stay byte-identical for every method the tree evaluates:

| Fixed part | Where |
| --- | --- |
| Episode loop, selection, resume, rows | `benchmarks/citynav/run/cli.py` → `episode._run_episode` |
| Observation: the hole-free ortho over upstream's view square | `worlds/perception/observation.py::crop_observation` |
| Prior: the OSM tags-only bake | `tiles/citynav_2m_osmv3_v1` (`benchmarks/citynav/paths.py::tiles_dir`) |
| Flight: the six-action replay, every stop the reasoner saw and then the commit leg | `benchmarks/citynav/run/flight_model.py`, `replay.synthesize_compliant_trajectory` |
| Budget | `max_steps` in `configs/citynav.yaml`; `benchmarks/citynav/analysis/replay_at_budget.py` re-flies a run's recorded decisions under another |
| Scoring: the 20 m ring on the drone's final replay pose | `benchmarks/citynav/scoring.py::score_goal_prediction_citynav_native` |
| Readers and pairing | `benchmarks/citynav/analysis/{run_report,ab_report}.py` |

The policy seam is what runs between "episode loaded" and "stops flown,
target committed": here `WorldsCompiler.compile` (the Reasoners and the
tour) and `SearchLoop` (the Examiner, the Judge, the commit). A second
method fills that seam and nothing else; its rows land in the same row
format and pair against this method's run episode by episode (`ab_report`).
`configs/*.yaml` name the method with `policy:` (`worlds`, or a package under
`baselines/`; `benchmarks/citynav/run/config.py::POLICIES` names the entry the
runner resolves for each, so the runner never imports a baseline), and
[`baselines/README.md`](../baselines/README.md) carries the
two ports, GeoNav and ViSA, with every substitution each makes for this
substrate.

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
| The mission: compile, one stop at a time, recompile, Judge, commit | `benchmarks/flight/harness.py::FlightHarness` (`start` / `at_stop` / `tasking` / `end`; `resume` reuses a recorded compile) |
| The observation from a camera frame: the sensor's ground rectangle as the projection corners | `worlds/perception/frame_observation.py::live_observation` |
| Another process as the vehicle (the aircraft's ground station): line-JSON on stdin/stdout | `benchmarks/flight/stdio_server.py` |
| The twin: a kinematic vehicle over the ortho, a revision landing mid-leg, a recorded sortie's frames (`--frames` needs `pyproj`, the `flight` extra's one package, which the lock does not carry: `pip install 'pyproj>=3.6'`) | `benchmarks/flight/twin.py` |
| The paper's three field tasks: an unnamed parking lot grounded through a named building, a pool, a red SUV absent from the map | `benchmarks/stanford/paper_flights.json` (the `stanford_paper` set, `paths.LOCAL_SPLITS`) |
| The Roble twin in this tree's tile schema (its prior and ortho are not distributed) | `scripts/bake_stanford.sh` (`tiles/roble` → `tiles/roble_v1`), `configs/stanford.yaml` |

What differs from the bench, on purpose: the vehicle perceives and grades
one stop at a time, the segmenter's concept union grows with each compile
instead of freezing after the first, and a revised instruction recompiles
from the vehicle's pose and replaces the tour. Rows land through
`record.write_attempt` under one `run_manifest.json` per out root, so
`run_report` reads a flight root the way it reads a bench run, with one
difference that follows from the manifest: it selects every mission of the
set, so a sortie that flew only some of them is partial and reads only with
`--allow-partial`. `metrics.ended_by` and
`metrics.turns` say how the mission closed and how many operator turns it
took.
