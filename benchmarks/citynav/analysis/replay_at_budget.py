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

Success at ``budget`` is the final re-flown pose inside the ring the run
scored against (``success_radius_m`` in the manifest's resolved config).

Self-check. Re-flying at the run's own budget must reproduce the row's
``steps_taken`` and land within ``--pose-tol`` metres of its ``final_pos_xy``.
An episode that does not reproduce, or that flew but left no trajectory, is
excluded from both readings and counted. ``--max-mismatch`` is the share of such
episodes the read tolerates, default 0.0: a run measured at this commit
reproduces exactly.

``--episodes-of <root>`` restricts every root to that root's scored episodes;
a run that scores fewer episodes than it selected is refused unless
``--allow-partial``; ``--json`` prints the counts as JSON.

Usage:
  python -m benchmarks.citynav.analysis.replay_at_budget <root>... --budget 100
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.replay import episode_inputs, refly
from benchmarks.citynav.analysis.rows import is_crashed, pct
from benchmarks.citynav.paths import load_env
from benchmarks.citynav.run.config import load_config


def read(
    root: Path, budget: int, cfg, pose_tol: float, max_mismatch: float = 0.0,
    only: set[str] | None = None, *, allow_partial: bool = False,
) -> dict:
    """SR at ``budget`` over ``root``. ``only`` restricts it to those episodes,
    on the pick, so both readings cover one set."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    radius = scored.require_ring_m()
    out = {
        "root": root.name,
        "ring_m": radius,
        "selected": scored.selected,
        "shortfall": scored.shortfall,
        "own_budget": None,
        "scored": 0,         # scored episodes
        "sr_scored": 0,      # recorded SR over them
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
    for a in scored.episodes.values():
        sr = int(a.metrics["SR"])
        out["scored"] += 1
        out["sr_scored"] += sr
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


def render(r: dict, budget: int) -> None:
    own = r["own_budget"]
    excluded = r["mismatch"] + r["missing"]
    full_n = r["scored"] - excluded
    full_own = r["sr_replayable"] + r["sr_kept"]
    full_b = r["hit_budget"] + r["sr_kept"]
    print(f"\n=== {r['root']} === (ring {r['ring_m']:g} m)")
    if r["shortfall"]:
        print(f"*** PARTIAL (--allow-partial): {r['shortfall']} ***")
    print(
        f"scored {r['scored']} of {r['selected']} selected; replayable {r['replayable']}; "
        f"never flew {r['never_flew']} "
        f"(aborted before takeoff {r['aborted']}); crashed {r['crashed']}; excluded {excluded} "
        f"({r['mismatch']} do not reproduce, {r['missing']} left no trajectory)"
    )
    print(
        f"full selection (n={full_n}; an episode that never flew or crashed keeps its "
        f"recorded outcome): "
        f"SR@{own} = {pct(full_own, full_n)}  SR@{budget} = {pct(full_b, full_n)}"
    )
    rep = r["replayable"]
    print(
        f"replayable (n={rep}): SR@{own} = {pct(r['sr_replayable'], rep)}  "
        f"SR@{budget} = {pct(r['hit_budget'], rep)}  "
        f"delta {100 * (r['hit_budget'] - r['sr_replayable']) / rep:+.1f} points; "
        f"commit not reached at {budget}: {r['unreached']}"
    )


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--config", default="configs/citynav.yaml",
                    help="the run config whose flight model the replay flew under")
    ap.add_argument("--pose-tol", type=float, default=0.5)
    ap.add_argument(
        "--max-mismatch",
        type=float,
        default=0.0,
        help="share of flown episodes that may fail to re-fly, excluded and counted (default 0.0)",
    )
    _rows.add_episodes_of(ap)
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    only = _rows.episodes_of(args.episodes_of, allow_partial=args.allow_partial)

    cfg = load_config(args.config)
    # The replay narrates every truncation and every unreachable commit. A
    # shorter budget produces both by design, and the unreachable ones are
    # counted rather than read from the log.
    logging.disable(logging.ERROR)
    try:
        reads = [read(root, args.budget, cfg, args.pose_tol, args.max_mismatch, only,
                      allow_partial=args.allow_partial)
                 for root in args.roots]
    finally:
        logging.disable(logging.NOTSET)
    if args.json:
        _rows.print_json({"budget": args.budget, "roots": reads})
        return 0
    print(f"SR at {args.budget} actions, re-flying the shipped replay")
    if only is not None:
        print(_rows.restriction_line(only, args.episodes_of))
    for r in reads:
        render(r, args.budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
