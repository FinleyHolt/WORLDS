#!/usr/bin/env python3
"""Where each trajectory ended against the target's region (Fig. 2), and how
the episodes that entered it and then left it ended.

The region is the ring the run scored against, ``success_radius_m`` in the
manifest's resolved config (the paper's 20 m).

Every scored episode lands in one Fig. 2 flow, read off the row's own ``OSR``
(some pose along the replayed trajectory inside the region) and ``SR`` (the
final pose inside it):

  entered and finished      OSR = 1, SR = 1
  entered and left          OSR = 1, SR = 0
  never entered             OSR = 0

An entered-and-left episode then lands in exactly one way of ending, read off
its ``run/compliant_trajectory.json`` (the replay's own record:
``descent_xy``, ``n_steps``, ``walk_steps``, ``max_steps``,
``commit_reached``) and the row's ``metrics.sr_pred`` (the selected point
inside the region):

  selected outside     the final transit completed to a selected point
                       outside the region
  fallback after motion  the replay carried no commit leg: motion ended, and a
                       later fallback selection (or none) left the scored pose
                       where the walk stopped
  budget before transit  the action budget ran out on the sensing walk, before
                       the final transit began
  budget during transit  the walk finished inside the budget and the final
                       transit did not
  selected inside      the final transit completed to a selected point inside
                       the region and the discrete approach finished outside

An episode the method raised on after its replay (``status: crashed``) is
counted apart. Every other entered-and-left episode flew, so the runner left
its trajectory and its ``sr_pred``; a read missing either is refused, never
counted as an ending of its own.

The transit "completed" when the budget did not cut it: it arrived, or the
snap made no further progress. The two budget cases are told apart by the
actions the walk spent before the commit leg (``walk_steps``). Incorrect
positional selection is the first way's share; movement-budget exhaustion is
the two budget ways together.

A run that scores fewer episodes than it selected is refused unless
``--allow-partial``. ``--json`` prints the counts as JSON.

Usage:
  python -m benchmarks.citynav.analysis.trajectory_outcomes <root> [--episodes-of <root>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.replay import TRAJECTORY, trajectory
from benchmarks.citynav.analysis.rows import commits_nothing, is_crashed, pct
from benchmarks.citynav.paths import load_env

#: The ways an entered-and-left episode ends, in print order, with their labels.
ENDINGS = (
    ("selected_outside", "completed the final transit to a selected point outside the region"),
    ("fallback_after_motion", "ended motion before a later fallback selection"),
    ("budget_before_transit", "exhausted the budget before the final transit"),
    ("budget_during_transit", "exhausted the budget during the final transit"),
    ("selected_inside", "selected a point inside the region and finished outside"),
    ("crashed", "raised after the replay (scored as a failure)"),
)
#: Endings printed only when an episode lands in them.
_RARE = ("crashed",)


def ending(root: Path, row: dict) -> str:
    """How one entered-and-left episode ended: a key of ``ENDINGS``."""
    if is_crashed(row):
        return "crashed"
    traj = trajectory(root, row.get("workdir") or "")
    if traj is None:
        raise SystemExit(f"{root}: {row.get('episode_id')} entered the region and left it but "
                         f"left no {TRAJECTORY}; its ending cannot be read. Refusing")
    if not traj.get("descent_xy"):
        return "fallback_after_motion"
    budget = int(traj["max_steps"])
    if int(traj["n_steps"]) >= budget and not traj["commit_reached"]:
        return "budget_before_transit" if int(traj["walk_steps"]) >= budget else "budget_during_transit"
    sr_pred = (row.get("metrics") or {}).get("sr_pred")
    if sr_pred is None:
        raise SystemExit(f"{root}: {row.get('episode_id')} carries no sr_pred; its ending "
                         "cannot be read. Refusing")
    return "selected_inside" if sr_pred else "selected_outside"


def read(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """The Fig. 2 flows and the entered-and-left endings over ``root``'s scored
    episodes (restricted to ``only`` on the pick)."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    out = {"root": str(root), "ring_m": scored.require_ring_m(),
           "selection": _rows.selection_line(scored),
           "n": 0, "finished": 0, "entered_left": 0, "never_entered": 0,
           "sr_without_entry": 0, "fallback_without_commit": 0,
           **{key: 0 for key, _ in ENDINGS}}
    for a in scored.episodes.values():
        out["n"] += 1
        osr, sr = bool(a.metrics.get("OSR")), bool(a.metrics.get("SR"))
        if sr and osr:
            out["finished"] += 1
        elif sr:
            out["sr_without_entry"] += 1
        elif not osr:
            out["never_entered"] += 1
        else:
            out["entered_left"] += 1
            way = ending(root, a.row)
            out[way] += 1
            if way == "fallback_after_motion" and commits_nothing(a.row):
                out["fallback_without_commit"] += 1
    if not out["n"]:
        raise SystemExit(f"{root}: no scored episode; refusing")
    return out


def render(r: dict) -> None:
    n, el = r["n"], r["entered_left"]
    entered = r["finished"] + el
    print(f"\n=== {r['root']} ===")
    print(r["selection"])
    print(f"trajectory outcomes over {n} scored episodes (Fig. 2), "
          f"against the {r['ring_m']:g} m region:")
    print(f"  {'entered':<22} {pct(entered, n)}")
    print(f"    {'finished inside':<20} {pct(r['finished'], n)}")
    print(f"    {'entered and left':<20} {pct(el, n)}")
    print(f"  {'never entered':<22} {pct(r['never_entered'], n)}")
    if r["sr_without_entry"]:
        print(f"  *** finished inside without entering: {r['sr_without_entry']} "
              "(OSR and SR came from different geometry) ***")
    print(f"entered and left, by how the episode ended (n={el}):")
    for key, label in ENDINGS:
        if r[key] or key not in _RARE:
            print(f"  {label:<72} {pct(r[key], el)}")
    if r["fallback_without_commit"]:
        print(f"    (of the fallback-after-motion episodes, {r['fallback_without_commit']} "
              "selected nothing)")
    budget = r["budget_before_transit"] + r["budget_during_transit"]
    print(f"incorrect positional selection {pct(r['selected_outside'], el)}; "
          f"movement-budget exhaustion {pct(budget, el)}")


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    _rows.add_episodes_of(ap)
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    only = _rows.episodes_of(args.episodes_of, allow_partial=args.allow_partial)
    reads = [read(root, only, allow_partial=args.allow_partial) for root in args.roots]
    if args.json:
        _rows.print_json(reads)
        return 0
    if only is not None:
        print(_rows.restriction_line(only, args.episodes_of))
    for r in reads:
        render(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
