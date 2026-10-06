# `benchmarks/citynav`: the CityNav harness

The harness that runs a policy (WORLDS, or a baseline under `baselines/`)
over the **CityNav** benchmark and scores it the upstream way (NE / SR / OSR,
plus Anderson SPL as `spl_pos`). `scripts/fetch_upstream.sh` lays out the
dataset root and checks the pinned files, and `scripts/bake_data.sh`
rasterizes and bakes; the pinned `third_party/citynav` submodule is the
rasterizer and the reference the scoring and the view square are checked
against (`third_party/README.md`).

The harness drives the method in `worlds/` and the method imports nothing
from here (`tests/test_the_layers_import_downward.py`); the baselines build
on the runner's public seam, and the runner never imports them.

**Open first:**
- `run/cli.py`: the `worlds-bench` CLI: episode selection, endpoint
  discovery, the run manifest, worker fan-out, and `--check`.
- `run/episode.py`: the per-episode engine `cli.py` drives (load the block →
  the policy seam → pre-flight compile → compliant-parallel sweep → Judge →
  replay → score). `worlds/README.md` §4 walks it. Its public names are the
  seam a baseline (`baselines/seam.py`) and a flight
  (`benchmarks/flight/harness.py`) build on.
- `run/config.py`: the run config, its `base:` chain, the keys it exports to
  the method's env knobs, and `POLICIES`, the table of methods a config may
  name (a baseline's entry resolved by name at dispatch).
- `run/replay.py` over `run/action_snap.py` + `run/flight_model.py`: the
  six-action decomposition of a leg, the discrete executor, and the replay
  every scored trajectory comes from.
- `scoring.py`: NE / SR / OSR / `spl_pos`, as upstream
  `gsamllavanav/evaluate.py` scores them, and the car / building / other
  referent split (`classify_referent`) `run_report` prints SR by.
- `bake_osm_tiles.py`: `tiles/citynav_2m_osmv3` → the runtime tiles (graph,
  mask cache, scene, meta per block); `scripts/bake_data.sh` step 2. The
  graph itself is built by `worlds/sws` (`osm_prior.py` files each row under
  its class, `graph/builder.py` builds the edges).

Also here: `dataset.py` (a CityNav split row as an episode; `objects.json`
loaded as the answer key, for scoring only), `paths.py` (the dataset, tile
and raster roots, the pinned split hash `UPSTREAM_SPLIT_SHA256`, the success
criterion and the bake's content hash), `run/episode_runner.py` and
`run/record.py` (one attempt's directory and its ledger row),
`episodes.py` (the ledger), `run_manifest.py` (the run's identity), and
`analysis/` (the readers, [`analysis/README.md`](analysis/README.md)).

**Paper anchor:** one episode = one *sensing tour* over the Structured World
State graph, ending in a Judge commit; the drone's final replay pose is scored
against the CityNav 20 m success radius.
