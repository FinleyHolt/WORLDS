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
first fully complete attempt, by start time); every reader selects through it,
and every reader takes the success bit from the row's `metrics.SR` rather than
recomputing it.

The readers read what this tree's runner writes and nothing older: the ledger
row `run_benchmark/record.py` lands, the root's `run_manifest.json`, and the
attempt's `flight/commit_decision.json`, `flight/judge/extension_<n>.json`,
`compile/turn_<n>/tour.json`, and `run/compliant_trajectory.json`. A root
flown by an earlier revision of the runner is not read.

## Which reader derives which number in the paper

| Paper quantity | Reader |
| --- | --- |
| Table I, WORLDS on all 5,311 episodes: SR, OSR, SPL; the 11 pre-takeoff aborts and any crashed episodes, each scored as a failure | `run_report <full_root>` |
| SR given entry: 76.2% for the control against 49.4% and 45.6% for the adapted baselines | `run_report` (`conversion(SR\|OSR)`), the control as `run_report <full_root> --episodes-of <arm_root>` |
| Selected-node provenance: detected nodes selected in 1,787 of 5,311 episodes, 975 succeed (54.6% SR, 35.4% of all successes); prior 1,778 of 3,513 (50.6%) | `run_report <full_root>` (`provenance` lines) |
| An arm read over another arm's episode set (the control on the 1,000 shared episodes) | `run_report <root> --episodes-of <arm_root>` |
| Full-split cost: median prompt tokens and requests per episode over the episodes with a token record, summed worker hours | `run_report <root>` (`cost per episode`, `cost totals`) |
| Fig. 2: 68.6% of trajectories enter the 20 m region, 51.8% finish there, 16.8% enter and leave, 31.4% never enter; the 890 that enter and leave split 675 / 125 / 29 / 22 / 39 (selected outside, fallback after motion, budget before and during the final transit, selected inside), so 75.8% wrong selection and 5.7% budget | `trajectory_outcomes <full_root>` |
| Completed sensing legs end a median 1.44 m and at most 2.59 m from the requested centres, altitude error below 1 m | `leg_accuracy <full_root>` |
| Paired Examiner contrast: 149 succeed only with it, 90 only without, 351 with both; McNemar exact p; bootstrap CI on the delta | `ab_report <full_root> <no_examiner_root>` |
| Fig. 3c, SR at 100 and 200 actions on the same 5,300 replayable episodes (44.0% and 51.9%), and on the full selection with the aborts as failures | `replay_at_budget --budget 100 <full_root>` |
| Table II on the 922 episodes all four K arms planned and judged: requested map objects 2.28 / 3.27 / 4.41 / 5.65 and sensing stops 1.13 / 1.20 / 1.26 / 1.39 over the initial tour, candidate coverage 54.0 / 61.1 / 69.2 / 77.2% (a lower bound; the unresolved share beside it) | `candidate_coverage <k1_root> <k2_root> <k4_root> <k8_root>` |
| Table III: per arm SR, per-episode mean input and generated tokens (k) over the episodes with a token record, median requests, summed worker hours; the control row is the full run on the shared 1,000 | `arm_table <full_root> <arm_root> [...] --episodes-of <arm_root>` |
| Fig. 3a, 3b: SR per arm; no-commitment episodes 45 / 16 / 14 / 4 at K = 1 / 2 / 4 / 8 against the control's 1 | `arm_table` (`SR%`, `no-commit`), same command |
| Fig. 3d: SR and generated tokens per episode at every reasoning-effort rung, per harness, and the best SR within a per-episode token budget; the totals behind "38.3M generated tokens" | `arm_table <rung_root> [...] --frontier --episodes-of <arm_root>` (`generated M`) |
| Re-fly recorded tours and commits under this tree's replay | `rescore_replay <root>` |

Ground truth (`target_xy`, per-candidate distances) reaches these readers
deliberately and never reaches a model-facing path.

## Provenance

Every run writes `run_manifest.json` at flight start: git commit, config and
its sha, the served model, the bake's content sha, and the episode selection.
`run_report` checks the bake against this checkout and prints
`bake: verified` or names the mismatch. A number read from a run that does not
verify is not comparable to the paper's.

`ab_report` pairs two roots only when their manifests agree on the episode
selection (identical, or one seed-1234 window nested in the other, as the
1,000 shared episodes sit inside the full run), the tile bake, and the served
model; `--allow-mismatch selection|bake|model` overrides one class by name.
The config keys, arm flags, and code commit two arms differ in are printed
beside the result, never refused.
