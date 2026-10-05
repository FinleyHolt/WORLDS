# `worlds/bench`: CityNav evaluation harness

The harness that runs the WORLDS agent over the **CityNav** benchmark and
scores it the upstream way (NE / SR / OSR, plus Anderson SPL as `spl_pos`).
`scripts/fetch_upstream.sh` lays out the dataset root and checks the pinned
files, and `scripts/bake_data.sh` rasterizes and bakes; the pinned
`third_party/citynav` submodule is the rasterizer and the reference the
scoring and the view square are checked against (`third_party/README.md`).

**Open first:**
- `cli.py`: the `worlds-bench` CLI: episode selection, endpoint discovery,
  the run manifest, worker fan-out, and `--check`.
- `run_citynav.py`: the per-episode engine `cli.py` drives (pre-flight
  compile → compliant-parallel sweep → Judge → six-action replay → score).
  `worlds/README.md` §4 walks it.
- `eval.py`: NE / SR / OSR / `spl_pos`, as upstream `gsamllavanav/evaluate.py`
  scores them, and the car / building / other referent split
  (`classify_referent`) the summary reports beside them.
- `action_snap.py` + `flight_model.py`: the six-action decomposition of a leg
  and the discrete executor the replay flies.
- `feature_tour.py`: the cursor over `tour.json`'s stops, and the stops a
  Judge pass appends.
- `bake_osm_tiles.py`: `tiles/citynav_2m_osmv3` → the runtime tiles (graph,
  mask cache, scene, meta per block); `scripts/bake_data.sh` step 2.

Also here: `adapter.py` (a CityNav split row as an episode; `objects.json`
loaded as the answer key, for scoring only), `paths.py` (the dataset, tile
and raster roots, and the pinned split hash `UPSTREAM_SPLIT_SHA256`),
`episode.py` (the harness's pose and visit state).

**Paper anchor:** one episode = one *sensing tour* over the Structured World
State graph, ending in a Judge commit; the drone's final replay pose is scored
against the CityNav 20 m success radius.
