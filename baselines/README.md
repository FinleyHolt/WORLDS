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
| episode loop, selection, resume, rows | the bench's | `worlds/bench/cli.py`, `benchmarks/citynav/run_benchmark/` |
| served model | discovered from `/v1/models` at startup, the same serve as the headline arm | `worlds/llm/endpoint_spec.py` |
| sampling envelope | `thinking_sampling_kwargs(temperature=T)`, T per method (`seam.TEMPERATURE`) | `worlds/llm/sampling.py` |
| thinking dial | the request-side `reasoning_effort` per method (`seam.REASONING_EFFORT`); nothing sent rides the server default | `seam.BaselineHarness.llm_json` |
| sensor | upstream's view square from the 0.1 m/px ortho, resampled to `rgb_upscale_px`, north-up | `seam.BaselineHarness.observe` → `worlds/perception/observation.py` |
| start altitude | the seeded 100–150 m band | `worlds/bench/run_citynav.py::_sample_start_altitude` |
| prior | the OSM rows of the block; a landmark is a row with a `name` tag | `seam.BaselineHarness.landmarks` |
| detector | the run's SAM 3.1 client and `sam:` block | `seam.BaselineHarness.detect` |
| budget | 200 actions, priced per teleport in the six-action space | `seam.Budget` |
| replay and score | the visited stops and the commit through `_synthesize_compliant_trajectory`, the 20 m ring on the replay pose | `seam.run_baseline_episode` |
| row | the headline row; `commit_path` is the policy's tier, the policy's own numbers ride as `metrics.<policy>_*` | `seam.run_baseline_episode`, `flight/commit_decision.json` |

`configs/baseline_<policy>.yaml` is `configs/citynav.yaml` plus `policy:`;
`tests/test_baseline_configs_differ_by_policy_only.py` pins that. The manifest
stamps `method.policy` and `method.reasoning_effort`. `baseline_geonav.yaml` is
the paper's GeoNav arm; `baseline_geonav_released.yaml` runs the same port
under the released token caps with thinking off.

## Running

```bash
worlds-bench --check --config configs/baseline_visa.yaml
# the paper's 1,000 shared episodes: seed 1234, offset 2656
worlds-bench --config configs/baseline_visa.yaml --split test_unseen \
    --sample-seed 1234 --sample-offset 2656 --limit 1000 --workers 16 --out-dir output/visa
python -m benchmarks.citynav.analysis.run_report output/visa
python -m benchmarks.citynav.analysis.ab_report output/worlds output/visa   # paired, McNemar
python -m baselines.visa.figures <attempt dir>        # the ViSA paper's Fig. 1/2 content for one episode
```

Every attempt directory carries `<policy>/` with each prompt, reply, render
and mark set the policy produced, so a row can be read back call by call.

## Two facts of this serve every baseline call answers to

| fact | measured | what the seam does |
| --- | --- | --- |
| an output grammar applies from the first token, so a `json_schema` call never opens the reasoning span | a recorded GeoNav action call: 49 completion tokens and no reasoning under `json_schema` strict; 8,192 tokens of reasoning and no answer without it | every call is free of grammar first (the model reasons, then answers in the JSON shape the prompt asks for); an answer that is not that JSON is reshaped by a second, constrained call with the dial off; a first call whose cap the reasoning exhausted falls back to the constrained call and is counted under `metrics.<policy>_reasoning_truncated`. `metrics.<policy>_reasoning_tokens` is the proof the dial applied. |
| a leg at a bearing the 30-degree turn cannot align paced over its target until the 1,024-action guard (1.2% of random legs, every exact diagonal) | `snap_to_actions` before `tests/test_action_snap.py`'s diagonal test | the snap ends a leg once a forward step would not shorten it (a harness fix, so the headline replay carries it from the same commit on) |

## Diagnostic knobs, never headlines

| knob | what | why |
| --- | --- | --- |
| `BASELINE_START_AGL_M=<m>` | the episode starts that many metres above the block's ground instead of in the protocol's absolute band; stamped in the manifest as an arm flag, and `ROOT_SUFFIX` names the arm's root | GeoNav's own harness flew 50 m above ground, where a car is forty pixels; an arm there says whether a port's verifier works when it can see, which the protocol band cannot say |

## Substitutions, per method

Each row is one place the port differs from the paper or the released code,
with the reason. Anything not listed is verbatim.

### GeoNav

The port follows the released code, `Xhtshr/geonav-official` (commit of
2026-07-06, MIT), not the paper's prose where the two differ; each such place
is marked `# released:` at the line. Substitutions are marked `# substitution:`.

| upstream | this port | why |
| --- | --- | --- |
| `agent.py:1645-1648`: `subtask_status` never resets, so the Navigate system prompt serves the whole episode | replicated | the released behaviour is the baseline |
| `city_scene_graph.py:174-201`: the merge score compares node kind, not class (α 0.95, ρ 4 m, threshold 0.8), so two object nodes merge only within ~1 m | replicated; the cross-kind semantic term is 0.0 where upstream loads MiniLM | `sentence-transformers` is not a dependency; the term moves the cross-kind merge radius by 7 cm |
| `llm_controller.py:475-477`: the complex-query path raises on a one-vs-two return mismatch and falls through to the operation-chain path | the chain path is called directly and the fall-through recorded | the same control flow without replaying dead calls |
| `city_scene_graph.py:1024-1042` and `agent.py:1743-1747`: two relation validators coerce in opposite directions (`adjacent_to`/`near_corner` → `contains`, and back) | both replicated | |
| `agent.py:989-1024`: `max_tokens=800` on the planner, action and chain calls; the extractor uncapped; DashScope `thinking: disabled` | two arms. `geonav` (headline): the serve's reasoning rung, the seam's free-call cap (`FREE_CALL_MAX_TOKENS`, 40,000) on every call. `geonav_released`: `reasoning_effort: none`, 800 on those three calls and 2,048 on the extractor | the controlled table holds the model and its reasoning rung fixed across methods; thinking tokens count against `max_tokens` here, so the released 800 truncates a reasoning call to an empty object (measured on a recorded run). DashScope's default output cap bounded the released extractor at 2,048 |
| `landmark_map.py:55-65`: per-episode landmark strings from `processed_descriptions.json`, matched by nearest Levenshtein name with no floor | one extraction call on the instruction (the paper's GPT-3.5 step) and `seam.match_landmarks` on distinctive tokens with a 0.6 floor | the file is not on disk; whole-name matching sent four of sixteen places to the wrong landmark on the first audit |
| `agent.py:1488`: Navigate ends when every landmark's centre is within 40 m; `get_enhanced_geo_relation` reports distance to the centre | distance to the landmark's area (`seam.landmark_distance`), 0 inside it | an OSM street unioned and buffered has a centroid hundreds of metres from every point of it, so Navigate never ended on a street landmark |
| GroundingDINO + MobileSAM, two passes per step (target, surroundings), mask pixels painted onto the map | one SAM 3.1 pass over the target and surrounding captions, split by label; the frame box's corners → world polygon painted; the 50 m / 3000 m² filters kept | the substrate's detector; the map scale is ~1.2 px/m |
| CityRefer landmark ids `f"{object_type}_{name}"` | the OSM row's bake category and name | the tenet: no CityRefer name reaches a prompt |
| upstream `cropclient` 1024² crop at a fixed 50 m; extractor boxes read as pixels of that crop | the harness's 2016 px frame at the seeded start altitude; the extractor is told the frame's pixel size ahead of the verbatim prompt, and a box whose four values all lie in [0, 1] is read as fractions of the frame | the protocol held fixed across methods; the served model answered in unit fractions on the smoke, which read as pixels would put every node in the frame's corner |
| the image part before the text part | the harness's user message puts text first | one message builder for both baselines |
| `selected_pos` used verbatim; teleports never clamped | both clamped to the block bounds | an ortho crop outside the block is empty |
| a Locate result becomes the pose | the Locate position is the commit and a priced teleport; unaffordable, it stays the commit and the replay's reserve flies it | the harness's budget and replay |
| `ExplorationAnalyzer` hue entropy via scikit-image | `matplotlib.colors.rgb_to_hsv` | not a dependency |
| a raw-frame PNG per step | map renders as JPEG and every prompt/reply per call under `<workdir>/geonav/` | |

Commit tiers: `geonav:graph` (a scene-graph node answered the query),
`geonav:vlm_pos` (the Locate prompt's `selected_pos`), `geonav:budget` (the
budget ended the walk), `geonav:timeout` (twenty iterations without a Locate).

### ViSA

| paper | this port | why |
| --- | --- | --- |
| VPG: Qwen3-VL-PLUS proposes open-vocabulary boxes | SAM 3.1 (`harness.detect`) proposes masks for the analysis call's concept phrases; the VLM verifies by mark id on the SoM frame | a live probe on the serve put the model's own boxes nowhere near a 45 px target in a 2016 px frame; the substrate's detector is the one the headline arm uses |
| stop: pixel centroid unprojected through intrinsics and altitude | the SAM mask's own ortho unprojection (`DetectedObject.world_xy`) | the exact form of the same operation on this sensor |
| guidance signal `g` as prose, "passed back to the Perception Phase as the textual prompt for the subsequent detection round"; the worked example rejects a candidate, sends `g` and "triggers a move primitive", and the next waypoint's VPG "adjusts its attention based on the feedback" | the VM's decision is one of the paper's four primitives with `g` beside it; `g` (prose plus `guidance_concepts`, the noun phrases a detector can act on) is the prompt of the next perception round wherever the executor goes, a waypoint after `move` or the new height after `ascend`/`descend` | a detector, not a VLM, acts on the signal here; an earlier port re-detected at the same pose, which the paper's example does not do |
| landmark prior from CityRefer (name, centroid, contour) | OSM rows with a `name` tag, matched by `seam.match_landmarks` on the names' distinctive tokens (ratio ≥ 0.6) | the tenet: no CityRefer name reaches a prompt; matching on whole names sent "Helmore building" to Mumford Building |
| the VM's stated inputs are the SoM frame and the instruction; landmarks reach it as marks (the depot in Fig. 2 is a detection box) | the matched landmarks also reach the VM as text (`VERIFY_PROMPT`'s `K_prior` block: each landmark's centroid offset from the view centre and whether its outline is in view) | the geographic-boundary stage needs the landmark's position when no mask marks it; the paper's Executor holds K_prior and the paper does not say how the VM sees it |
| landmark contours: CityRefer's paved surfaces and footprints | a street's OSM centreline widened to its carriageway (`width` tag, else `lanes` at 3.25 m, else a half-width by highway class, 5 m residential); a point feature a 10 m disc; a building its footprint | a 6 m ribbon never contained a parked car, so "on Willmore Road" could not hold where CityRefer's polygon held it |
| prompts: none published | `visa/prompts.py`, written from the paper's three-stage description; the paper's example guidance sentence is quoted as the shape of `guidance` | |
| step budget `T` unstated; altitude-change cap unstated | 200 actions through `seam.Budget`; ≤ 1 altitude change per waypoint | the harness budget; the cap bounds a loop the paper leaves open |
| stage 1 "defers decisions by marking targets as pending when visual evidence remains insufficient" | `pending_marks` beside `candidate_marks`; a pending mark is a fallback candidate below every attribute-matched one | the paper says pending exists, not what it feeds |
| the instruction's landmarks and target phrase reach the Executor and the VPG ("the Executor extracts the geographic contour of 'The Tram Depot' from the prior database"), by an unstated mechanism | one instruction-analysis call (`ANALYSIS_PROMPT`) yields the target phrase, its class and attributes, the landmark names and the surrounding phrases | the paper names the outcome, not the step |
| contour merging "identif[ies] intersection areas as priority search regions" | not implemented; the order is the TSP from the start over the greedy cover, which the same paragraph also prescribes | how priority and the TSP combine is unstated |
| waypoint generation is introduced "for instructions involving complex spatial constraints" | every episode plans coverage over its matched landmarks | what a simple instruction does instead is unstated |
| no-stop fallback unstated | the strongest pending candidate (attribute-matched, most stages passed, then confidence) → `visa:pending`; none → the last stop → `visa:exhausted`; the budget ending the walk → `visa:budget` | every episode commits something the ring can score, and the tier says how |
| `max_tokens` unstated | the seam's free-call cap (`seam.FREE_CALL_MAX_TOKENS`, reasoning included) on the analysis and verification calls | the reasoning span is never cut short of the answer |
| the VPG proposes boxes for the instruction's own phrases ("red car", the depot) | SAM 3.1 is prompted with the attributed target phrase, the surrounding phrases and the landmark nouns, never the bare class; up to 80 masks are marked (`MAX_MARKS`), the described object's class first, surroundings next, landmark-class masks last, each tier by confidence | a bare class returned every car in view, 80 marks on a car instruction; the probe on twenty first frames measured the verifier hitting 5 of 18 with fifteen class marks against 2 of 18 with eighty |
