#!/usr/bin/env python3
"""SR at a different action budget, by re-flying the shipped replay (Fig. 3c).

The recorded tours and commits are re-flown through ``analysis.replay`` at the
chosen budget; no model runs. Two readings per root, both printed:

* the full selection: every scored episode. An episode that never flew (a
  pre-takeoff abort) did not move at any budget, and one the method raised on
  (``status: crashed``) is a scored failure wherever its replay got to, so
  both keep their recorded outcome, a failure, and are counted. At the run's
  own budget this row's SR is ``run_report``'s SR.
* the replayable episodes: the ones whose recorded tour re-flies, the set
  Fig. 3c draws both budgets on (5,300 of the full split's 5,311, the 11
  aborts excluded). Its SR at the run's own budget is the recorded SR restated
  on that set.

Self-check. Re-flying at the run's own budget must reproduce the row's
``steps_taken`` and land within ``--pose-tol`` metres of its ``final_pos_xy``.
An episode that does not reproduce, or that flew but left no trajectory, is
excluded from both readings and counted. ``--max-mismatch`` is the share of such
episodes the read tolerates, default 0.0: a run measured at this commit
reproduces exactly.

Usage:
  python -m benchmarks.citynav.analysis.replay_at_budget <root>... --budget 100
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from benchmarks.citynav.analysis.replay import episode_inputs, refly
from benchmarks.citynav.analysis.rows import is_crashed, load_attempts, scored_episode_ids
from worlds.bench.run_citynav import _load_config

RING_M = 20.0


def read(
    root: Path, budget: int, cfg, radius: float, pose_tol: float, max_mismatch: float = 0.0,
    only: set[str] | None = None,
) -> dict:
    """SR at ``budget`` over ``root``. ``only`` restricts it to those episodes,
    on the pick, so both readings cover one set."""
    attempts, _ = load_attempts(root)
    if only is not None:
        attempts = {eid: a for eid, a in attempts.items() if eid in only}
    out = {
        "root": root.name,
        "own_budget": None,
        "selected": 0,       # scored episodes
        "sr_selected": 0,    # recorded SR over them
        "never_flew": 0,     # no trajectory and zero steps
        "aborted": 0,        # of never_flew: no commit
        "crashed": 0,        # the method raised: a scored failure, never re-flown
        "sr_kept": 0,        # recorded SR over never_flew and crashed
        "replayable": 0,     # reproduced at the run's own budget
        "sr_replayable": 0,  # recorded SR over replayable
        "hit_budget": 0,     # SR at ``budget`` over replayable
        "unreached": 0,      # replayable with a commit the re-fly at ``budget`` did not arrive at
        "mismatch": 0,       # re-fly does not reproduce the row
        "missing": 0,        # flew, but no trajectory on disk
    }
    for a in attempts.values():
        if a.metrics.get("SR") is None:
            continue
        sr = int(a.metrics["SR"])
        out["selected"] += 1
        out["sr_selected"] += sr
        if is_crashed(a.row):
            # Whatever pose its replay reached, the run scored it a failure;
            # a re-fly would credit that pose at any budget.
            out["crashed"] += 1
            out["sr_kept"] += sr
            continue
        found = episode_inputs(root, a.row.get("workdir") or "", a.row)
        if found is None:
            if int(a.metrics.get("steps_taken") or 0) > 0:
                out["missing"] += 1
                continue
            out["never_flew"] += 1
            out["sr_kept"] += sr
            out["aborted"] += (a.row.get("commit_path") or "none") == "none"
            continue
        traj, start_xy, start_alt = found
        own = int(traj.get("max_steps") or 0)
        if out["own_budget"] not in (None, own):
            raise SystemExit(f"{root}: episodes flew under budgets {out['own_budget']} and {own}")
        out["own_budget"] = own

        steps, own_state = refly(cfg, own, traj, start_xy, start_alt)
        if (steps != int(a.metrics["steps_taken"])
                or math.dist(own_state.pose_xy, a.row["final_pos_xy"]) > pose_tol):
            out["mismatch"] += 1
            continue
        out["replayable"] += 1
        out["sr_replayable"] += sr

        pose_b = refly(cfg, budget, traj, start_xy, start_alt)[1].pose_xy
        out["hit_budget"] += int(math.dist(pose_b, a.row["target_xy"]) <= radius)
        # Arrived as the replay's own ``commit_reached`` counts it: within the
        # flight model's arrival tolerance of the commit.
        commit = traj.get("descent_xy")
        if commit and math.dist(pose_b, commit) > cfg.flight_model.arrival_tol_m:
            out["unreached"] += 1

    if not out["replayable"]:
        raise SystemExit(f"{root}: no episode carries a replayable trajectory; refusing.")
    excluded = out["mismatch"] + out["missing"]
    share = excluded / (out["replayable"] + excluded)
    if share > max_mismatch:
        raise SystemExit(
            f"{root}: {excluded}/{out['replayable'] + excluded} ({100 * share:.1f}%) of flown "
            f"episodes do not re-fly ({out['mismatch']} do not reproduce, {out['missing']} left no "
            f"trajectory), above --max-mismatch {max_mismatch}. Refusing."
        )
    return out


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else f"{num}/0 (--)"


def render(r: dict, budget: int) -> None:
    own = r["own_budget"]
    excluded = r["mismatch"] + r["missing"]
    full_n = r["selected"] - excluded
    full_own = r["sr_replayable"] + r["sr_kept"]
    full_b = r["hit_budget"] + r["sr_kept"]
    print(f"\n=== {r['root']} ===")
    print(
        f"scored {r['selected']}; replayable {r['replayable']}; never flew {r['never_flew']} "
        f"(aborted before takeoff {r['aborted']}); crashed {r['crashed']}; excluded {excluded} "
        f"({r['mismatch']} do not reproduce, {r['missing']} left no trajectory)"
    )
    print(
        f"full selection (n={full_n}; an episode that never flew or crashed keeps its "
        f"recorded outcome): "
        f"SR@{own} = {_pct(full_own, full_n)}  SR@{budget} = {_pct(full_b, full_n)}"
    )
    rep = r["replayable"]
    print(
        f"replayable (n={rep}): SR@{own} = {_pct(r['sr_replayable'], rep)}  "
        f"SR@{budget} = {_pct(r['hit_budget'], rep)}  "
        f"delta {100 * (r['hit_budget'] - r['sr_replayable']) / rep:+.1f} points; "
        f"commit not reached at {budget}: {r['unreached']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--config", default="configs/citynav.yaml")
    ap.add_argument("--radius", type=float, default=RING_M)
    ap.add_argument("--pose-tol", type=float, default=0.5)
    ap.add_argument(
        "--max-mismatch",
        type=float,
        default=0.0,
        help="share of flown episodes that may fail to re-fly, excluded and counted (default 0.0)",
    )
    ap.add_argument(
        "--episodes-of",
        type=Path,
        default=None,
        help="restrict every root to the episodes this run root scores",
    )
    args = ap.parse_args(argv)
    only = scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")

    # The replay narrates every truncation and every unreachable commit. A
    # shorter budget produces both by design, and the unreachable ones are
    # counted rather than read from the log.
    logging.disable(logging.ERROR)

    cfg = _load_config(args.config)
    print(f"SR at {args.budget} actions, re-flying the shipped replay (ring {args.radius:.0f} m)")
    if only is not None:
        print(f"over the {len(only)} episodes {args.episodes_of} scores")
    for root in args.roots:
        render(read(root, args.budget, cfg, args.radius, args.pose_tol, args.max_mismatch, only),
               args.budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
