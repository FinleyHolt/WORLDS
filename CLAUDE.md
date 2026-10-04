# WORLDS: notes for contributors and coding agents

`README.md` is the tour; `worlds/README.md` maps the paper's concepts to code.
Keep this file short.

## How the tree is built

- **Run from the repo root.** Three packages: `worlds` (the method),
  `benchmarks` (the CityNav and flight harnesses and their readers),
  `baselines` (the adapted comparison policies). `serving/` runs in its own GPU
  env and is never pip-installed.
- **The gate is `ruff check .` and `pytest`.** With a bake at
  `tiles/citynav_2m_osmv3_v1`, a further ~130 tests run against it; run them
  before touching the bake, the graph, or the prior.
- **Clean cutover.** Replace and delete in the same change and redirect every
  caller. No aliases, wrappers, or compatibility flags. Names describe purpose,
  never history.
- **Repo prose is stateless.** No "currently", "new", "now". A number lives in
  a table beside the reader that derives it.

## Load-bearing science (breaking these changes what the number means)

- **The method is the paper's.** K Reasoners run Interpret, Ground, Ask over the
  Structured World State through two read-only tools, `search_features` (Find)
  and `get_feature_context` (Inspect); a deterministic planner compiles their
  view requests into one tour; the Examiner answers each question at each stop
  with PASS/FAIL/UNKNOWN; the Judge commits a graph object or requests another
  pass.
- **The commit is a graph object the Judge names.** Below the Judge's answer
  sit deterministic tiers (forced-enum re-judge, rank-0 consensus, ground
  walk, pre-flight binding, first grounded leaf). Every row stamps
  `commit_path`. Never add a nearest-to-pose binding or a candidate cap.
- **The prior is OSM tags, verbatim, and nothing else.**
  `tiles/citynav_2m_osmv3` is the prior. No CityRefer object, name,
  description, or type reaches a bake, a tool, or a prompt; `objects.json` is
  the answer key and `tests/test_prior_is_osm_only.py` keeps it there.
  Footprint relations are baked into the graph's edges and built for runtime
  detections at upsert; distances and bearings come from centroids at
  tool-call time.
- **The sensor is the hole-free ortho at native resolution.** The view square
  is upstream's (`side = 2·(altitude − ground)`), resampled to
  `rgb_upscale_px`; SAM 3.1 runs SAHI-tiled at 1008 px. `gt_perfect` is a
  diagnostic upper bound and never a headline.
- **Every frame a model reads is north-up**, whichever way the vehicle faces
  (`worlds/perception/frame_observation.py`).
- **The budget is 200 primitive actions.** The replay flies every stop the
  Reasoners saw, then the commit leg, and the budget cuts wherever it cuts;
  SR is the 20 m ring on the final replay pose. Never serve a budget fact to
  the model.
- **Never disable or cap reasoning on the reasoners.** Speed comes from the
  serving layer.

## Measuring

- **Canonical readers only** (`benchmarks/citynav/analysis/`); never
  hand-parse `episodes.jsonl`.
- **Every number carries its run manifest** (git commit, config sha, bake
  sha, served model). `run_report` prints `bake: verified` or the number is
  not comparable.
- **A comparison is paired.** Run both arms on the same episode selection and
  read them with `ab_report` (McNemar, bootstrap CI, flip counts).
