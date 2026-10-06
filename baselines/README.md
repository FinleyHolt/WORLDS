# Baselines under the harness

The two adapted baselines of the paper's controlled comparison (Table I,
"Shared episodes and inputs"), measured on the substrate WORLDS is measured
on: GeoNav (arXiv 2504.09587; code `github.com/Xhtshr/geonav-official`, MIT)
and the ViSA-inspired policy (arXiv 2603.08007; no code release). Each fills the seam
`worlds/README.md` §7 names, between "episode loaded" and "stops flown, target
committed", and nothing else. `seam.py` is that contract; `geonav/policy.py`
and `visa/policy.py` are one method each.

## What is held fixed

| part | value | where |
| --- | --- | --- |
| episode loop, selection, resume, rows | the bench's | `benchmarks/citynav/run/` (`cli.py`, `episode_runner.py`, `record.py`) |
| served model | discovered from `/v1/models` at startup, the same serve as the headline arm | `worlds/llm/endpoint_spec.py` |
| sampling envelope | `thinking_sampling_kwargs(temperature=T)`, T per method (`seam.TEMPERATURE`) | `worlds/llm/sampling.py` |
| thinking dial | the run config's `reasoning_effort` (0.99), sent through `thinking_sampling_kwargs` on every call but the two reasoning-off fallbacks (the reshape, and the re-ask after a reasoning span that ate the cap); nothing sent rides the server default | `seam.BaselineHarness.llm_json` |
| sensor | upstream's view square from the 0.1 m/px ortho, resampled to `rgb_upscale_px`, north-up | `seam.BaselineHarness.observe` → `worlds/perception/observation.py` |
| start altitude | upstream's start z, the split row's `trajectory[0]` z, held to [ground + 1 m, the ceiling] | `benchmarks/citynav/run/episode_setup.py::start_altitude` |
| prior | the OSM rows of the block; a landmark is a row with a `name` tag | `seam.BaselineHarness.landmarks` |
| detector | the run's SAM 3.1 client and `sam:` block | `seam.BaselineHarness.detect` |
| budget | 200 actions, priced per teleport in the six-action space | `seam.Budget` |
| replay and score | the visited stops and the commit through `benchmarks/citynav/run/replay.py::synthesize_compliant_trajectory`, the 20 m ring on the replay pose (`benchmarks/citynav/run/finish.py::finish_episode`) | `seam.run_baseline_episode` |
| row | the headline row; `commit_path` is the policy's tier | `seam.run_baseline_episode`, `flight/commit_decision.json` |

`configs/baseline_<policy>.yaml` names `base: citynav.yaml` and sets only
`policy:`; `tests/baselines/test_baseline_configs_differ_by_policy_only.py` pins that. The manifest
stamps `method.policy` and `method.reasoning_effort`, and its prompt hash
covers every file of the policy's package, `seam.py`, the method trees a
baseline serves through (`worlds/llm`, `worlds/perception`, `worlds/util`,
`worlds/sws`, and the seam's two `worlds/search` modules) and the harness
modules that decide what a model reads
(`benchmarks/citynav/run_manifest.py::prompt_sources`).

## Running

```bash
worlds-bench --check --config configs/baseline_visa.yaml
# the paper's 1,000 shared episodes: seed 1234, offset 2656
worlds-bench --config configs/baseline_visa.yaml --split test_unseen \
    --sample-seed 1234 --sample-offset 2656 --limit 1000 --workers 32 --out-dir output/visa
python -m benchmarks.citynav.analysis.run_report output/visa
python -m benchmarks.citynav.analysis.ab_report output/full output/visa   # paired, McNemar
```

Every attempt directory carries `<policy>/` with each prompt, reply, render
and mark set the policy produced, so a row can be read back call by call.

## How a baseline call reaches the model

`BaselineHarness.llm_json` sends every call free of grammar first, as upstream
GeoNav's planner, action and chain calls go out and as its parser reads the
JSON out of the reply text. The model reasons, then answers in the JSON shape
the prompt asks for, which one appended sentence names
(`seam._with_answer_shape`); a prompt that asks for a bare array keeps its
own words, and the array is read under the schema's one key. The answer is
the reply's last JSON object that carries the schema's required keys. An
answer that is not that JSON is reshaped by a second, constrained call with
reasoning off. A first call whose cap the reasoning exhausted is asked again,
its own messages under the grammar with reasoning off. `<policy>/calls.json`
records which of the three answered each call, and the attempt's
`flight/llm/transcript.jsonl` holds each call's reply, its
`reasoning_content` included.

## Substitutions, per method

Each row is one place the port differs from the paper or the released code,
with the reason. Anything not listed is verbatim.

### GeoNav

The port follows the released code, `Xhtshr/geonav-official` (commit
`925fe1a76c096d89d35a9736f4a98efe1c9c92ce`, 2026-07-06, MIT), not the paper's
prose where the two differ; each such place
is marked `# released:` at the line. Substitutions are marked `# substitution:`.
The prompts the released loop sends are in `geonav/prompts.py`, byte for byte.

| upstream | this port | why |
| --- | --- | --- |
| `agent.py:1645-1648`: `subtask_status` never resets, so the Navigate system prompt serves the whole episode | replicated | the released behaviour is the baseline |
| `agent.py:1126-1132`, `:1252-1255`, `:1515`: a sub-goal strategy other than exactly `Navigate`, `Search` or `Locate` gets the Locate system prompt and the Locate prompt on the raw frame with no scene-graph query; its reply moves nothing and the sub-goal never completes | replicated | the released behaviour is the baseline |
| `city_scene_graph.py:174-201`: the merge score compares node kind, not class (α 0.95, ρ 4 m, threshold 0.8), so two object nodes merge only within ~1 m | replicated; the cross-kind semantic term is 0.0 where upstream loads MiniLM | `sentence-transformers` is not a dependency; the term moves the cross-kind merge radius by 7 cm |
| `llm_controller.py:475-477`: the complex-query path raises on a one-vs-two return mismatch and falls through to the operation-chain path | the chain path is called directly and the fall-through recorded | the same control flow without replaying dead calls |
| `city_scene_graph.py:1024-1042` and `agent.py:1743-1747`: two relation validators coerce in opposite directions (`adjacent_to`/`near_corner` → `contains`, and back) | both replicated | |
| `agent.py:1294-1311` (`generate_operation_chain`): the parsed chain reaches `recursive_query` as the reply states it | the same, less an empty `relation_type` (`policy._operation_chain`) | the reshape's schema states `relation_type` on every op, so a reshaped chain carries an empty one on ops that take none |
| `agent.py:1257-1276`: an action or Locate reply that does not parse is asked again until one parses, and only a call that raises counts toward three tries, after which the drone stays put; `llm_controller.py:64`: the extractor tries twice; the chain is asked once; `agent.py:1632`: the planner is asked until a reply parses | an action or Locate call has three tries, each a free call and at most one reshape, after which the drone stays put; the extractor and the chain as upstream, each try a free call and at most one reshape; the planner tries twice, after which the episode ends as a crash, scored 0 | the episode must end |
| `llm_controller.py:64-68` (`understand`): the scene-graph extractor is sent under `response_format={"type": "json_object"}` | sent free of grammar, as every baseline call is, its answer read against `policy.GRAPH_SCHEMA` and reshaped when it is not that JSON | one call path for every baseline call (`seam.BaselineHarness.llm_json`) |
| `agent.py:989-1024`: `max_tokens=800` on the planner, action and chain calls; the extractor uncapped; DashScope `thinking: disabled` | the config's reasoning effort and the seam's free-call cap (`seam.FREE_CALL_MAX_TOKENS`) on every call | the controlled table holds the model and its reasoning rung fixed across methods; thinking tokens count against `max_tokens` here, so an 800-token cap ends a reasoning call before its answer |
| `landmark_map.py:55-65`: per-episode landmark strings from `processed_descriptions.json`, matched by nearest Levenshtein name with no floor | one extraction call on the instruction (the paper's GPT-3.5 step) and `seam.match_landmarks` on distinctive tokens with a 0.6 floor | the file is not on disk; on whole names a shared generic word (Building, Road) decides the match |
| `agent.py:1488`: Navigate ends when every landmark's centre is within 40 m; `get_enhanced_geo_relation` reports distance to the centre | distance to the landmark's area (`seam.landmark_distance`), 0 inside it | an OSM street unioned and buffered has a centroid hundreds of metres from every point of it, so Navigate never ended on a street landmark |
| GroundingDINO + MobileSAM, two passes per step (target, surroundings), mask pixels painted onto the map | one SAM 3.1 pass over the target and surrounding captions, split by label; the frame box's corners → world polygon painted; the 50 m / 3000 m² filters kept | the substrate's detector; the map scale is ~1.2 px/m |
| CityRefer landmark ids `f"{object_type}_{name}"` | the OSM row's bake category and name | the tenet: no CityRefer name reaches a prompt |
| `gsamllavanav/space.py:110-150` (`xyxy_to_global_bbox`, through `llm_controller.build_scene_graph`): image columns map onto the camera's left axis at (altitude − ground) / width metres per pixel, which mirrors east–west and halves each offset from the frame centre | each box corner through the frame's own ground corners (`worlds.perception.geolocate.frame_px_to_world`, the headline arm's unprojection) | a scene-graph node lands where the frame shows its object |
| `llm_controller.py:270-309` (`build_scene_graph`): every box is projected before the per-node `try`, so one malformed box raises out of the episode loop | each box is projected inside the per-node `try` (`scene_graph.ingest_subgraph`), so a malformed box drops its own node | a crash scores 0 and discards the walk |
| `agent.py:1632-1642`: the planner is asked until a reply parses, and a plan without `sub_goals` raises | a plan without sub-goals becomes Navigate, Search, Locate on the instruction (`policy._default_plan`) | a crash scores 0 and discards the walk |
| upstream `cropclient` 1024² crop at a fixed 50 m; extractor boxes read as pixels of that crop | the harness's 2016 px frame at the seeded start altitude; the extractor is told the frame's pixel size ahead of the verbatim prompt, and a box whose four values all lie in [0, 1] is read as fractions of the frame | the protocol held fixed across methods; the served model can answer in unit fractions, which read as pixels would put every node in the frame's corner |
| the image part before the text part | the harness's user message puts text first | one message builder for both baselines |
| each prompt's own answer format; `agent.py:121-302` (`extract_json_from_msg`) reads the first `json` code fence, else the whole reply, after its repairs | the last user turn of every call but the operation chain's also carries one sentence naming the JSON object, its keys and its schema (`seam._with_answer_shape`); the answer is the reply's last JSON object that carries the schema's required keys, read as written and then after upstream's `//`-comment and trailing-comma cleanups; the chain prompt asks for a bare array, read as `{"operations": [...]}` | the free call's answer is checked against the schema's required keys before any reshape; a format template echoed ahead of the answer carries the same keys |
| `selected_pos` used verbatim; teleports never clamped | both clamped to the block bounds | an ortho crop outside the block is empty |
| `agent.py:1089-1096`: a Locate reply without `selected_pos` is "stop"; a null or malformed one raises in the pose update | anything but two finite numbers is "stop" at the current pose; the reshape's schema lets `selected_pos` be null | a crash scores 0 and discards the walk; a reshape held to two numbers restates "no position" as `[0, 0]` |
| a Locate result becomes the pose | the Locate position is the commit and a priced teleport; unaffordable, it stays the commit, and the replay flies the commit leg with whatever budget the walk left | the harness's budget and replay |
| `ExplorationAnalyzer` hue entropy via scikit-image | `matplotlib.colors.rgb_to_hsv` | not a dependency |
| a raw-frame PNG per step | map renders as JPEG and every prompt/reply per call under `<workdir>/geonav/` | |

Commit tiers: `geonav:graph` (a scene-graph node answered the query),
`geonav:vlm_pos` (the Locate prompt's `selected_pos`), `geonav:stop` (the
Locate prompt named no position; the current pose), `geonav:budget` (the
budget ended the walk), `geonav:timeout` (twenty iterations without a Locate).

### ViSA

| paper | this port | why |
| --- | --- | --- |
| VPG: Qwen3-VL-PLUS proposes open-vocabulary boxes | SAM 3.1 (`harness.detect`) proposes masks for the analysis call's concept phrases; the VLM verifies by mark id on the SoM frame | the served model's own boxes miss a 45 px target in a 2016 px frame; the substrate's detector is the one the headline arm uses |
| stop: pixel centroid unprojected through intrinsics and altitude | the SAM mask's own ortho unprojection (`DetectedObject.world_xy`) | the exact form of the same operation on this sensor |
| guidance signal `g` as prose, "passed back to the Perception Phase as the textual prompt for the subsequent detection round"; the worked example rejects a candidate, sends `g` and "triggers a move primitive", and the next waypoint's VPG "adjusts its attention based on the feedback" | the VM's decision is one of the paper's four primitives with `g` beside it; `g` (prose plus `guidance_concepts`, the noun phrases a detector can act on) is the prompt of the next perception round wherever the executor goes, a waypoint after `move` or the new height after `ascend`/`descend`; a `move` at the last waypoint ends the walk | a detector, not a VLM, acts on the signal here, and the paper's example moves before it detects again |
| landmark prior from CityRefer (name, centroid, contour) | OSM rows with a `name` tag, matched by `seam.match_landmarks` on the names' distinctive tokens (ratio ≥ 0.6) | the tenet: no CityRefer name reaches a prompt; matching on whole names sends "Helmore building" to Mumford Building |
| the VM's stated inputs are the SoM frame and the instruction; landmarks reach it as marks (the depot in Fig. 2 is a detection box) | the matched landmarks also reach the VM as text (`VERIFY_PROMPT`'s `K_prior` block: each landmark's centroid offset from the view centre and whether its outline is in view) | the geographic-boundary stage needs the landmark's position when no mask marks it; the paper's Executor holds K_prior and the paper does not say how the VM sees it |
| landmark contours: CityRefer's paved surfaces and footprints | a street's OSM centreline widened to its carriageway (`width` tag, else `lanes` at 3.25 m, else a half-width by highway class, 5 m residential); a point feature a 10 m disc; a building its footprint | CityRefer's road landmarks are the paved surface, so a car "on Willmore Road" lies inside one; a bare centreline ribbon does not contain it |
| prompts: none published | `visa/prompts.py`, written from the paper's three-stage description; the paper's example guidance sentence is quoted as the shape of `guidance` | |
| step budget `T` unstated; altitude-change cap unstated; waypoint count unstated | 200 actions through `seam.Budget`; ≤ 1 altitude change per waypoint; the greedy cover stops at 20 waypoints (`waypoints.MAX_STOPS`) | the harness budget; the caps bound loops the paper leaves open |
| stage 1 "defers decisions by marking targets as pending when visual evidence remains insufficient" | `pending_marks` beside `candidate_marks`; a pending mark is a fallback candidate below every attribute-matched one | the paper says pending exists, not what it feeds |
| the instruction's landmarks and target phrase reach the Executor and the VPG ("the Executor extracts the geographic contour of 'The Tram Depot' from the prior database"), by an unstated mechanism | one instruction-analysis call (`ANALYSIS_PROMPT`) yields the target phrase, its class and attributes, the landmark names and the surrounding phrases | the paper names the outcome, not the step |
| contour merging "identif[ies] intersection areas as priority search regions" | not implemented; the order is the TSP from the start over the greedy cover, which the same paragraph also prescribes | how priority and the TSP combine is unstated |
| waypoint generation is introduced "for instructions involving complex spatial constraints" | every episode plans coverage over its matched landmarks, over the whole block when none matched | what a simple instruction does instead is unstated |
| where the first perception happens is unstated; the worked example perceives first "at the initial observation point" | the first perception is at the plan's first waypoint | the waypoints are the plan's observation points |
| no-stop fallback unstated | the strongest candidate (attribute-matched before pending, then most stages passed, then confidence) → `visa:pending`; none → the last stop → `visa:exhausted`; the budget ending the walk → `visa:budget` | every episode commits something the ring can score, and the tier says how |
| `max_tokens` unstated | the seam's free-call cap (`seam.FREE_CALL_MAX_TOKENS`, reasoning included) on the analysis and verification calls | the reasoning span is never cut short of the answer |
| the VPG proposes boxes for the instruction's own phrases ("red car", the depot) | SAM 3.1 is prompted with the attributed target phrase, the surrounding phrases, the landmark names as the instruction writes them and the analysis call's concept phrases, never the bare class; up to 80 masks are marked (`MAX_MARKS`), the described object's class first, surroundings next, landmark-class masks last, each tier by confidence | a bare class marks every car in view and fills the mark cap on a car instruction, where the paper's VPG proposes boxes for the attributed phrase |

Commit tiers: `visa:stop` (the verifier stopped on a mark), `visa:pending`
(the strongest pending candidate), `visa:exhausted` (nothing pending; the last
stop), `visa:budget` (the budget ended the walk).
