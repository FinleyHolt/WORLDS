# benchmarks.citynav.analysis: the run readers

Read-only, offline readers over a finished run root (`episodes.jsonl` plus one
directory per attempt). No GPU, no services, no model. Run them from the repo
root:

```bash
python -m benchmarks.citynav.analysis.<reader> <run_root> [...]
```

Never hand-parse `episodes.jsonl`: an episode can carry several attempts, and
some rows are infrastructure casualties that never got a fair run.
`rows.py` is the one definition of which attempt is an episode's result (its
first fully complete attempt, by start time) and of which episodes a reader
scores (those whose result carries `metrics.SR`). Every reader but
`episode_trace`, which reads one episode's result attempt
(`rows.load_attempts`), reads through `rows.load_scored`, takes the success bit from the row's `metrics.SR` rather
than recomputing it, and takes the ring from the run manifest's resolved
config (`success_radius_m`). `--episodes-of <root>` means one thing in every
reader that takes it, and every reader prints its numbers as JSON on `--json`.

A reader never shrinks a denominator in silence. Every reader that reads
through `rows.load_scored` refuses a root
whose scored episodes are not its whole selection, episode by episode (the
manifest's `selection.episode_ids`, or every episode `--episodes-of` names),
and names the shortfall: an episode only ever an infrastructure casualty, an
attempt killed before it landed a row, a row without an `SR`, and a scored
episode the run did not select, which no number counts; it also counts the
ledger's undecodable lines.
Resuming the run into the same root finishes it; `--allow-partial` reads it as
it stands and prints the shortfall beside every number.

The readers read what this tree's runner writes: the ledger
row `run/record.py` lands, the root's `run_manifest.json`, and the
attempt's `flight/commit_decision.json`, `flight/judge/extension_<n>.json`,
`flight/llm/transcript.jsonl`, `compile/turn_<n>/tour.json`,
`compile/turn_<n>/race.json`, `compile/turn_0000/finalized/r<i>.json`,
`compile/turn_<n>/stop_<k>/stop_round.json`, `run/compliant_trajectory.json`,
`run/graph.json`, and a baseline's `<policy>/calls.json`.

## Which reader derives which number in the paper

The run roots, as the repository README's commands name them:

| Root | Config | Episodes |
| --- | --- | --- |
| `output/full` | `configs/citynav.yaml` | all 5,311 |
| `output/no_examiner` | `configs/abl/no_examiner.yaml` | the shared 1,000 |
| `output/reasoners_{1,2,4,8}` | `configs/abl/reasoners_{1,2,4,8}.yaml` | the shared 1,000 |
| `output/visa`, `output/geonav` | `configs/baseline_visa.yaml`, `configs/baseline_geonav.yaml` | the shared 1,000 |
| `output/effort/<harness>_<setting>` | a harness's config with `SEARCH_SAMPLING_REASONING_EFFORT=<setting>` | the shared 1,000 |

The shared-1,000 control is the full run read over an arm's episodes
(`--episodes-of`), never a separate run. The numbers and table
labels below are those of arXiv v1. In arXiv v2, v1's Table III is Table II, and
v1's Table II is reported in the text.

| Paper number | Command |
| --- | --- |
| Table I, WORLDS on all 5,311: SR, OSR, SPL; the pre-takeoff aborts and any crashed episodes, each scored as a failure | `run_report output/full` |
| Table I, WORLDS (control) on the shared 1,000 | `run_report output/full --episodes-of output/no_examiner` |
| Table I, No Examiner, One Reasoner (K = 1), ViSA-inspired, GeoNav (adapted) | `run_report output/no_examiner output/reasoners_1 output/visa output/geonav` |
| SR given entry: 76.2% for the control, 49.4% and 45.6% for the adapted baselines | `conversion(SR\|OSR)` on the two lines above |
| Examiner contrast: the paired delta, its 95% CI, McNemar's p and the four cells | `ab_report output/full output/no_examiner` |
| Selected-node provenance: detected nodes selected in 1,787 of 5,311 episodes, 975 succeed (54.6% SR, 35.4% of all successes); prior 1,778 of 3,513 (50.6%) | `run_report output/full` (`provenance` lines) |
| Table II on the 922 episodes all four K arms planned and judged: requested map objects and sensing stops over the initial tour, candidate coverage (a lower bound; the unresolved share beside it) | `candidate_coverage output/reasoners_1 output/reasoners_2 output/reasoners_4 output/reasoners_8` |
| Fig. 3a: SR at K = 1, 2, 4, 8 against the control; no-commitment episodes 45 / 16 / 14 / 4 against the control's 1 | `arm_table output/full output/reasoners_1 output/reasoners_2 output/reasoners_4 output/reasoners_8 --episodes-of output/reasoners_1` (`SR%`, `no-commit`) |
| Fig. 3b: the control against No Examiner | `arm_table output/full output/no_examiner --episodes-of output/no_examiner` |
| Fig. 3c: 44.0% at 100 actions and 51.9% at 200 on the same 5,300 replayable episodes; the full selection beside it, an episode that never flew or crashed keeping its recorded failure | `replay_at_budget --budget 100 output/full` |
| Fig. 3d: SR and generated tokens per episode at every reasoning-effort setting, per harness, and the best SR within a per-episode token budget | `arm_table output/full output/effort/worlds_* output/visa output/effort/visa_* output/geonav output/effort/geonav_* --frontier --episodes-of output/no_examiner` |
| Fig. 3d text: 46.5% with 38.3M generated tokens at effort 0.9 against GeoNav's 27.7% with 42.3M; 71.1% fewer tokens for 3.5 points from 0.99 to 0.9 | `SR%` and `generated M` in the command above |
| Table III: SR, per-episode mean input and generated tokens (k) and median model requests over every scored episode, summed worker hours | `arm_table output/full output/reasoners_1 output/reasoners_2 output/reasoners_4 output/reasoners_8 output/no_examiner output/visa output/geonav --episodes-of output/no_examiner` |
| Limitations (one run, shared targets, cities): SR's 95% interval, Wilson's and a bootstrap that resamples targets (`map_name` and `target_xy`), and SR by city (the `map_name` before `_block_`) | `run_report output/full` (`SR 95% CI`, `SR by city`); arm_table prints both intervals per arm |
| The Judge and its ladder: SR by the extensions the Judge flew (its passes in `flight/judge/` that asked for another pass and placed a stop; 0, 1 or 2) and by the tier that committed (`commit_path` after its last `:`) | `run_report output/full` (`Judge extensions used`, `commit tier`) |
| Full-split cost: median 1.63M prompt tokens and 114 requests per episode; 1,936 worker hours (each over every scored episode) | `run_report output/full` (`cost per episode`, `cost totals`) |
| Table III's worker hours split: the hours spent perceiving (`metrics.perception_s`: render, segment, fold) and the SAM frames per episode, over the episodes whose row carries them | `run_report output/full output/no_examiner` (`perception (`, `worker h`) |
| Table III caveats: the requests cancelled before the serve reported their usage (`llm_usage.cancelled`; a culled Reasoner's among them), and each baseline's answered calls by mode from `<policy>/calls.json` (`free`, `free+extract`, `truncated+constrained`); upstream's NE beside SR | `run_report output/full output/visa output/geonav` (`cancelled requests`, `call modes`, `NE`) |
| Spend by stage beside Table III and Fig. 3d: per-episode requests, input and generated tokens and call-seconds for Interpret, Ground, Ask, the stop rounds, the Examiner, the Judge and compaction, with the compile races' launched, kept and cancelled Reasoners (`race.json`) | `stage_cost output/full output/no_examiner --episodes-of output/no_examiner` (`stop_round`, `transcripts:`) |
| Fig. 2: 68.6% of trajectories enter the 20 m region, 51.8% finish there, 16.8% enter and leave, 31.4% never enter; the 890 that enter and leave split 675 / 125 / 29 / 22 / 39 (selected outside, fallback after motion, budget before and during the final transit, selected inside), 75.8% wrong selection and 5.7% budget | `trajectory_outcomes output/full` |
| Where each miss was lost, per arm (extends Fig. 2): pre-flight abort, no commit (flown, and nothing committed), ground miss (no retained Reasoner's pre-flight candidate inside the ring), lost in the sweep, Judge mis-selection, navigation (a commit leg flew to a point inside the ring), budget before transit (the replay's walk spent the budget before the commit leg to a point inside the ring began), commit after motion | `failure_stages output/full output/no_examiner output/reasoners_1 output/reasoners_2 output/reasoners_4 output/reasoners_8 output/effort/worlds_* --episodes-of output/no_examiner` (`ground miss`, `lost in the sweep`, `Judge mis-selection`, `navigation`) |
| Fig. 4 as a rate: the share of the Judge's own commits that override the Reasoners' plurality, against the pre-flight votes and the latest, with SR in each stratum, per K | `vote_override output/full output/reasoners_1 output/reasoners_2 output/reasoners_4 output/reasoners_8 --episodes-of output/reasoners_1` (`overrode the plurality`, `plurality`, `minority`, `unvoted`) |
| Completed sensing legs end a median 1.44 m and at most 2.59 m from the requested centres, altitude error below 1 m | `leg_accuracy output/full` |

Three panels read what the runner records for them (every reader below
takes `--episodes-of` and `--json`):

| Panel | Command |
| --- | --- |
| Geometric checks per arm: the sweep's pass, fail and no-bearing rates over every stop's `sweep_records`, by axis, and their agreement with the Examiner's verdict on the same candidate and question; the No-Examiner arm has the geometry alone | `verification output/full output/no_examiner` |
| Examiner calibration per arm: the share of PASS, FAIL and UNKNOWN verdicts on ranked candidates whose object lies inside the ring, and the same by confidence bin; prior objects placed from the bake, detected ones from `run/graph.json` | `examiner_calibration output/full` |
| Graph growth per arm: mean detected nodes after each stop's fold (`metrics.detected_nodes_by_stop`), and their distribution at the episode's end (`metrics.detected_nodes`) and by class (`run/graph.json`), crashes counted apart | `graph_growth output/full output/no_examiner` |

Fig. 4 traces one episode: `episode_trace output/full <episode_id>` prints its
pre-flight votes and rankings, every compile turn's requested map objects
and stops, the Examiner's PASS / FAIL / UNKNOWN counts per graded candidate,
each Judge pass, the commit, and every named candidate's distance to the
target.

`run_report` also prints the serve's prefix-cache hit rate
(`llm_usage.cached_tokens` over `prompt_tokens`, over the rows that carry
the count; `n/a` when none does), and what the transport, the segmenter and
the stop round's deadline cost the scored episodes without failing them, each counter
with its total and the episodes it touched (`metrics.reasoners_lost_to_transport`,
`metrics.stop_rounds_lost_to_transport`, `metrics.late_stop_results`,
`metrics.sam_tiles_failed`, `llm_usage.transport_failures`,
`llm_usage.timed_out`, the attempts that outran their timeout, and
`llm_usage.transport_retries`, the attempts the transport retried), then SR
over two subsets as a sensitivity check: the episodes nothing was lost in
(every counter but the timeouts and the retries zero) and the episodes no
transport fault touched at all. It prints the infra attempts and their errors, and an
episode left as persistent infra (`--max-infra-attempts`) is part of the
shortfall it names.

Each reader's module docstring defines its statistics: which episodes a
denominator holds, where a mean or a median is taken, and how arms are paired.
Ground truth (`target_xy`, per-candidate distances) reaches these readers
deliberately and never reaches a model-facing path.

## Provenance

Every run writes `run_manifest.json` at flight start
(`benchmarks/citynav/run_manifest.py`), the one place a run's identity is
listed:

- the git commit, the host and the start time;
- the config resolved through its `base:` chain, and its sha;
- the episode selection: the split, `--sample-seed`, `--sample-offset`,
  `--limit`, and every selected episode id and their hash;
- the served model, the id requests are sent under, its context window, its
  tokenizer (by name and by the sha256 of the `tokenizer.json` it loaded), and
  the model the SAM replicas' `/health` names, as discovery measured them;
- the bake's path, name and content sha;
- the inputs it is scored against: the split's sha256, and each ortho
  raster's sha256 from the `SHA256SUMS` that
  `scripts/bake_data.sh` step 1 writes beside them (a run over rasters
  without it is refused);
- the prompt hash, `prompts.prompt_sha256`, over every source that can build
  a served text (below) and the sensor description;
- `scoring_sha256`, over the modules that turn a commit into a score
  (`run_manifest.SCORING_SOURCES`: the replay, its action snap,
  the rows and the scorer);
- the arm's environment flags, `search_env_flags` (every set
  `run_manifest.ARM_ENV_FLAGS`), and the method stamp
  (`method`: the policy and the reasoning effort);
- the Python and package versions loaded, the host's environment
  (`run_manifest.AUDITED_ENV`: the data, bake and tokenizer paths and the
  endpoint URLs), and every resume with the commit, host, endpoints,
  environment and package versions it ran under.

Its identity keys (`run_manifest.IDENTITY_KEYS`) are the resolved config's
sha, the scoring hash, the split and selection, the served model, the id
requests are sent under, the served window, the tokenizer's sha256, the SAM
model, the ortools and OpenCV versions, the bake's sha, the split's hash, the
checksums of the selected blocks' ortho rasters, the prompt hash, the arm's flags (the effort among them) and the
policy: a resume that differs on any of them is refused, and
one that differs elsewhere is recorded in `resumes`. Where a host keeps the
bake or the tokenizer (`SEARCH_CITYNAV_TILES`, `SEARCH_COMPACT_TOKENIZER_NAME`)
is no part of the identity; their content is.

The prompt hash is over source, by one rule
(`run_manifest.py::prompt_sources`): every file git tracks under `worlds/`
(its data files included), where every served text is built and which
imports no harness, plus the harness modules
whose code decides what a model reads (`benchmarks/citynav/dataset.py`, which
description is the instruction; `run/config.py`, which key reaches which knob
a prompt reads; `run/block.py`, which of a block's features the tools read;
the episode's phases, `run/episode.py`, `run/episode_setup.py`,
`run/preflight.py`, `run/pass_sweep.py`, `run/perceive.py`,
`run/stop_round.py` and `run/adjudicate.py`, which stops a pass serves, at
which pose and step, through which search loop; and
`benchmarks/flight/harness.py`, the same for a flight). A baseline's hash
swaps `worlds/` for its own package, `baselines/seam.py` and the method trees
it serves through (`worlds/llm`, `worlds/perception`, `worlds/util`,
`worlds/sws`, and the two `worlds/search` modules the seam reads a stop and
writes a commit through). Outside a git checkout every file on disk counts,
and `prompts.sources_listed_by` says so. A test holds that every harness module handing the method or the
transport a model's input is hashed.

`run_report` checks the bake and the inputs against this checkout (the ortho
rasters by their `SHA256SUMS` entries) and prints `bake: verified` only when
every one matches, else names the mismatch or
what it could not check; a verified run whose split is not the one the
paper drew from says so on the same line. A number read from a run that
does not verify, or from another split, is not comparable to the paper's.

`ab_report` pairs two roots only when their manifests agree on the episode
selection (identical, or one seed-1234 window nested in the other, as the
1,000 shared episodes sit inside the full run), the tile bake, the served
model, and the inputs (the split's sha256);
`--allow-mismatch selection|bake|model|inputs` overrides one class by name.
The pairing must cover every episode of the inner selection. The 2x2 cells name the arm
that succeeds (`only A (full) succeeds`), so no arm reads as the treatment.
The resolved config keys, arm flags, prompt hash, and code commit two arms
differ in are printed beside the result, never refused; a config key the run
exports to an arm flag is listed once, as the flag.
