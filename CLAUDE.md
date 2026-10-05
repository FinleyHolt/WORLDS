# WORLDS: notes for contributors and coding agents

`README.md` is the tour; `worlds/README.md` maps the paper's concepts to code.
Keep this file short.

## How the tree is built

- **Run from the repo root.** Three packages: `worlds` (the method),
  `benchmarks` (the CityNav and flight harnesses and their readers),
  `baselines` (the adapted comparison policies). The tree is a client of two
  endpoints it does not ship: an OpenAI-compatible chat endpoint and a SAM 3.1
  `/segment` server (`worlds/README.md` §1).
- **The gate is `ruff check .` and `pytest`.** With a bake at
  `tiles/citynav_2m_osmv3_v1`, a further ~140 tests run against it; run them
  before touching the bake, the graph, or the prior.
- **Clean cutover.** Replace and delete in the same change and redirect every
  caller. No aliases, wrappers, or compatibility flags. Names describe purpose,
  never history.
- **Repo prose is stateless.** No "currently", "new", "now". A number lives in
  a table beside the reader that derives it.

## Load-bearing science (breaking these changes what the number means)

- **The method is the paper's.** L Reasoners launch and the first M whose
  tour plans reach a grounded question are kept; each runs Interpret, Ground,
  Ask over the Structured World State through two read-only tools,
  `search_features` (Find) and `get_feature_context` (Inspect); a
  deterministic planner compiles their view requests into one tour; at each
  stop the Examiner grades every question about an object on that stop's own
  marked frame, PASS/FAIL/UNKNOWN; the Judge commits a graph object or
  requests another pass.
- **The commit is a graph object.** Below the Judge's answer sit rank-0
  consensus, a re-judge constrained to groundable candidates, a ground walk,
  and the pre-flight binding (then the first grounded leaf);
  `worlds/README.md` §4 gives their order. Every row stamps `commit_path`.
  Never add a nearest-to-pose binding or a candidate cap.
- **The prior is OSM tags, verbatim, and nothing else.**
  `tiles/citynav_2m_osmv3` is the prior. No CityRefer object, name,
  description, or type reaches a bake, a tool, or a prompt; `objects.json` is
  the answer key and `tests/test_prior_is_osm_only.py` keeps it there.
  Footprint relations are baked into the graph's edges and built for runtime
  detections at upsert; distances and bearings come from centroids at
  tool-call time.
- **The sensor is the hole-free ortho at native resolution.** The view square
  is upstream's (`side = 2·(altitude − ground)`), resampled to
  `rgb_upscale_px`; SAM 3.1 runs SAHI-tiled at 1008 px.
- **Every frame a model reads is north-up**, whichever way the vehicle faces
  (`worlds/perception/frame_observation.py`).
- **The budget is 200 primitive actions.** The replay flies every stop the
  Reasoners saw, then the commit leg, and the budget cuts wherever it cuts;
  SR is the 20 m ring on the final replay pose. Never serve a budget fact to
  the model.
- **A failure of the method is a scored zero.** A pre-flight abort scores
  SR, OSR and SPL of zero and an exception the method raises lands as a
  `crashed` row; only an infrastructure fault, or a map with no ground truth,
  leaves the denominator.
- **Never disable or cap reasoning on the reasoners.** Speed comes from the
  serving layer.

## Measuring

- **Canonical readers only** (`benchmarks/citynav/analysis/`); never
  hand-parse `episodes.jsonl`.
- **Every number carries its run manifest** (git commit, config sha, bake
  sha, served model, the hash over every served prompt, the split and
  answer-key hashes). `run_report` prints `bake: verified` or the number is
  not comparable, and a resume under a changed arm or input is refused.
- **A comparison is paired.** Run both arms on the same episode selection and
  read them with `ab_report` (McNemar, bootstrap CI, flip counts).
