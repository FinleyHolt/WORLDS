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
- `run/episode.py`: the per-episode engine `cli.py` drives, read in the
  order of the paper's Algorithm 1 (`_fly_episode`): setup → the policy
  seam → pre-flight compile → the pass sweep → replay → score.
  `worlds/README.md` §4 walks it. Its public names are the seam a baseline
  (`baselines/seam.py`) and a flight (`benchmarks/flight/harness.py`) build
  on. Each phase is its own module, its docstring tied to the paper:

  | Module | Phase | Algorithm 1 |
  | --- | --- | --- |
  | `run/block.py` | a block's baked prior loaded, walled against CityRefer descriptions, and probed before a run | inputs (G) |
  | `run/episode_setup.py` | the graph and its mask cache, the start altitude, the perception client, the search loop | inputs (G, ξ) |
  | `run/preflight.py` | the blocking compile, the concept freeze, and the check that the tour has a stop (one with none aborts before takeoff, scored as a failure) | lines 1-5 |
  | `run/pass_sweep.py` | the passes, each Phase A → B+C → the Judge | lines 6-14 |
  | `run/perceive.py` | Phase A: every stop placed, rendered, segmented, folded into the graph | line 8 |
  | `run/stop_round.py` | Phases B and C: the Examiner per stop and every Reasoner's stop round, one round (and one state object) per pass, under the deadline | lines 9-10 |
  | `run/adjudicate.py` | the Judge after each pass, its extension stops, the post-replay fallback | lines 11-15 |
  | `run/replay.py` | the stops and the commit leg as a discrete six-action flight under the budget | lines 16-18 |
  | `run/finish.py` | the reached pose scored; every row an episode lands (flown, aborted, crashed, and the provisional row written before takeoff, which no reader scores) | line 18 |
- `run/config.py`: the run config, its `base:` chain, the keys it exports to
  the method's env knobs, and `POLICIES`, the table of methods a config may
  name (a baseline's entry resolved by name at dispatch).
- `run/action_snap.py` + `run/flight_model.py`: the six-action
  decomposition of a leg and the discrete executor the replay flies.
- `scoring.py`: NE / SR / OSR / `spl_pos`, as upstream
  `gsamllavanav/evaluate.py` scores them, and the car / building / other
  referent split (`classify_referent`) `run_report` prints SR by.
- `bake_osm_tiles.py`: `tiles/citynav_2m_osmv3` → the runtime tiles (graph,
  mask cache, meta per block); `scripts/bake_data.sh` step 2. The
  graph itself is built by `worlds/sws` (`osm_prior.py` files each row under
  its class, `graph/builder.py` builds the edges).

Also here: `dataset.py` (a CityNav split row as an episode; `objects.json`
loaded as the answer key, for scoring only), `paths.py` (the dataset, tile
and raster roots, the pinned split hash `UPSTREAM_SPLIT_SHA256`, the success
criterion and the bake's content hash), `run/episode_runner.py` and
`run/record.py` (one attempt's directory and its ledger row),
`episodes.py` (the ledger), `run_manifest.py` (the run's identity), and
`analysis/` (the readers, [`analysis/README.md`](analysis/README.md)).

## An episode's start, and how an attempt ends

**Start pose.** Every episode starts from upstream CityNav's per-episode
start pose: the split row's `trajectory[0]` position, altitude and yaw
(`dataset.py::start_heading_deg`; a row with no heading is refused), the
altitude held to [ground + 1 m, `altitude_cap_m`]
(`run/episode_setup.py::start_altitude`). Every sensing stop flies at that
altitude, so it sets each frame's footprint. The
frames the models read stay north-up whichever way the drone faces, so the
heading reaches no prompt; only the executor pays for it, in the turns the
replay takes from that heading toward the first stop.

**Attempts.** Each attempt of an episode gets its own directory under the run
root, `citynav_<YYYYmmdd_HHMMSS>_<episode>_<pid>-<nonce>`
(`run/record.py::mint_workdir`), created exclusively; the readers order an
episode's attempts by the stamp. Every attempt lands as one of four rows:

| `status` | What happened | Scored | A resume |
| --- | --- | --- | --- |
| `ok` | the episode flew and was scored, or aborted before takeoff with no tour (a scored zero) | yes | skips it |
| `crashed` | the method raised; the row carries `error` and `traceback`, and scores zero | yes | skips it |
| `infra` | the attempt never got a fair run: a serve or segmenter outage, a CUDA or host out-of-memory, a full disk, a compile the infrastructure failed, a block whose bake or raster cannot load, a split row that does not parse or carries no start heading, or a map with no answer key (`worlds/search/reasoning/errors.py::is_infra_fault`). A ledger row with `error` and no metrics, and `llm_usage` when the runner knows what its calls spent | no | flies it again, up to `--max-infra-attempts` |
| `flying` | in `episode.json` only: the provisional row written before takeoff (`provisional: true`), which an attempt killed mid-flight leaves behind | no | flies it again |

A row also counts what the transport cost an episode it did not fail:
`metrics.reasoners_lost_to_transport` (Reasoners the compile lost to the
serve), `metrics.stop_rounds_lost_to_transport`, `metrics.sam_tiles_failed`,
and `llm_usage.transport_retries` and `llm_usage.transport_failures`
(attempts the transport retried, and calls the serve outlasted after every
retry). A
Judge call the transport loses after the replay leaves the episode scored,
with `commit_path` `judge_lost_to_transport:none`.

## Resuming a run

Re-run the same command into the same `--out-dir`. Every selected episode
that already has a scored row in `episodes.jsonl` is skipped, whether `ok` or
`crashed` (an exception the method raised is a scored zero and is not
retried). An episode with no row, because the run stopped mid-flight, flies
again, as does one whose only rows are `infra` (the attempt never got a fair
run: an endpoint fault, a CUDA out-of-memory), up to `--max-infra-attempts`
(3) of them; past that the episode is left out and reported as persistent
infra with its errors, by the run and by `run_report`, until the cap is
raised. Each attempt gets its own directory and earlier ones stay on disk. A
run holds its root for its lifetime (`.worlds-bench.lock`), and a second run
into the same root is refused. Before any episode flies, the run compares
itself with the root's `run_manifest.json` and refuses, naming each key, if
the resolved config, the split or selection, the served model, the bake, the
split's or answer key's hash, the ortho rasters, the served prompts, the
arm's environment flags or the method stamp differ; a new identity takes a
new `--out-dir`. A different git commit, host or `--workers` is recorded in
the manifest's `resumes`, not refused.

## Timeouts

`SEARCH_REASONER_TIMEOUT_S` (default 240 s) is how long one Reasoner call
waits for its answer; the Examiner's is the config's `examiner_timeout_s`
(600 s). A call that outruns its timeout is abandoned and sent again, and
the re-send samples a new answer, so on a serve slower than the timeout the
Reasoners spend tokens on answers nobody reads and answer differently. Raise
it for a slow serve (`.env.example` shows 3600). Both are arm flags the
manifest records, so set them before the first episode: a resume under
another value is refused.

**Paper anchor:** one episode = one *sensing tour* over the Structured World
State graph, ending in a Judge commit; the drone's final replay pose is scored
against the CityNav 20 m success radius.
