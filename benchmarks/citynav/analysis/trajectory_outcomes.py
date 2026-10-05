#!/usr/bin/env python3
"""Where each trajectory ended against the target's 20 m region (Fig. 2), and
how the episodes that entered it and then left it ended.

Every scored episode lands in one Fig. 2 flow, read off the row's own ``OSR``
(some pose along the replayed trajectory inside the region) and ``SR`` (the
final pose inside it):

  entered and finished      OSR = 1, SR = 1
  entered and left          OSR = 1, SR = 0
  never entered             OSR = 0

An entered-and-left episode then lands in exactly one way of ending, read off
its ``run/compliant_trajectory.json`` (the replay's own record:
``descent_xy``, ``n_steps``, ``walk_steps``, ``max_steps``,
``commit_reached``) and the row's ``sr_pred`` (the selected point inside the
region):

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
counted apart, as is one with no trajectory or no ``sr_pred``.

The transit "completed" when the budget did not cut it: it arrived, or the
snap made no further progress. The two budget cases are told apart by the
actions the walk spent before the commit leg (``walk_steps``). Incorrect
positional selection is the first way's share; movement-budget exhaustion is
the two budget ways together.

Usage:
  python -m benchmarks.citynav.analysis.trajectory_outcomes <root> [--episodes-of <root>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.citynav.analysis.replay import trajectory
from benchmarks.citynav.analysis.rows import is_crashed, load_attempts, scored_episode_ids

#: The ways an entered-and-left episode ends, in print order, with their labels.
ENDINGS = (
    ("selected_outside", "completed the final transit to a selected point outside the region"),
    ("fallback_after_motion", "ended motion before a later fallback selection"),
    ("budget_before_transit", "exhausted the budget before the final transit"),
    ("budget_during_transit", "exhausted the budget during the final transit"),
    ("selected_inside", "selected a point inside the region and finished outside"),
    ("crashed", "raised after the replay (scored as a failure)"),
    ("unrecorded", "left no trajectory or no sr_pred to classify"),
)
#: Endings printed only when an episode lands in them.
_RARE = ("crashed", "unrecorded")


def ending(root: Path, row: dict) -> str:
    """How one entered-and-left episode ended: a key of ``ENDINGS``."""
    if is_crashed(row):
        return "crashed"
    traj = trajectory(root, row.get("workdir") or "")
    if traj is None:
        return "unrecorded"
    if not traj.get("descent_xy"):
        return "fallback_after_motion"
    budget = int(traj["max_steps"])
    if int(traj["n_steps"]) >= budget and not traj["commit_reached"]:
        return "budget_before_transit" if int(traj["walk_steps"]) >= budget else "budget_during_transit"
    sr_pred = row.get("sr_pred")
    if sr_pred is None:
        return "unrecorded"
    return "selected_inside" if sr_pred else "selected_outside"


def read(root: Path, only: set[str] | None = None) -> dict:
    """The Fig. 2 flows and the entered-and-left endings over ``root``'s scored
    episodes (restricted to ``only`` on the pick)."""
    picked, _ = load_attempts(root)
    if only is not None:
        picked = {eid: a for eid, a in picked.items() if eid in only}
    out = {"n": 0, "finished": 0, "entered_left": 0, "never_entered": 0,
           "sr_without_entry": 0, "fallback_without_commit": 0,
           **{key: 0 for key, _ in ENDINGS}}
    for a in picked.values():
        if a.metrics.get("SR") is None:
            continue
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
            if way == "fallback_after_motion" and (a.row.get("commit_path") or "none") == "none":
                out["fallback_without_commit"] += 1
    if not out["n"]:
        raise SystemExit(f"{root}: no scored episode; refusing")
    return out


def _pct(num: int, den: int) -> str:
    return f"{num:>6} ({100 * num / den:5.1f}%)" if den else f"{num:>6} (  --  )"


def render(root: Path, r: dict) -> None:
    n, el = r["n"], r["entered_left"]
    entered = r["finished"] + el
    print(f"\n=== {root} ===")
    print(f"trajectory outcomes over {n} scored episodes (Fig. 2), against the 20 m region:")
    print(f"  entered                 {_pct(entered, n)}")
    print(f"    finished inside       {_pct(r['finished'], n)}")
    print(f"    entered and left      {_pct(el, n)}")
    print(f"  never entered           {_pct(r['never_entered'], n)}")
    if r["sr_without_entry"]:
        print(f"  *** finished inside without entering: {r['sr_without_entry']} "
              "(OSR and SR came from different geometry) ***")
    print(f"entered and left, by how the episode ended (n={el}):")
    for key, label in ENDINGS:
        if r[key] or key not in _RARE:
            print(f"  {label:<72} {_pct(r[key], el)}")
    if r["fallback_without_commit"]:
        print(f"    (of the fallback-after-motion episodes, {r['fallback_without_commit']} "
              "selected nothing)")
    budget = r["budget_before_transit"] + r["budget_during_transit"]
    print(f"incorrect positional selection {_pct(r['selected_outside'], el).strip()}; "
          f"movement-budget exhaustion {_pct(budget, el).strip()}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--episodes-of", type=Path, default=None,
                    help="restrict every root to the episodes this run root scores")
    args = ap.parse_args(argv)
    only = scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")
    for root in args.roots:
        render(root, read(root, only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
