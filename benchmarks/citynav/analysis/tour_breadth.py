"""How far an ensemble's view requests spread, and what the tour makes of them.

Each compiled turn writes ``<workdir>/compile/turn_<n>/tour.json``: one
``per_reasoner_plans`` entry per reasoner, each carrying the features it
wants seen (``observation.target_fid``) and where the planner would fly to
see them (``resolved_pose``), and the ``stops`` the planner compiled those
requests into. This reader counts, per ensemble width:

* how many distinct features the reasoners nominate;
* how many separate places those requests occupy, as the count of pose
  groups no two of which sit within a radius (``CLUSTER_RADII_M``);
* how many stops the tour compiles, and how many questions and observation
  requests the Examiner is handed.

The radii bracket the sensor: the view square is ``2·(altitude − ground)``,
about 240 m at CityNav altitudes, so requests inside one 120 m radius fall
in a single frame and a wider ensemble buys candidates in the same picture
rather than a second place to look.

Vacuity floor: a root with no readable ``tour.json`` is an error, never a
table of zeros.

Usage:
    python -m benchmarks.citynav.analysis.tour_breadth <run root> [...]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

#: Radii the request spread is counted at, in metres.
CLUSTER_RADII_M = (60.0, 120.0)


def pose_groups(poses: list[tuple[float, float]], radius_m: float) -> int:
    """Greedy count of pose groups no two of which lie within ``radius_m``."""
    kept: list[tuple[float, float]] = []
    for x, y in poses:
        if all(math.hypot(x - a, y - b) > radius_m for a, b in kept):
            kept.append((x, y))
    return len(kept)


def read_turn(tour: dict) -> dict | None:
    """One record per compiled turn, or ``None`` when no reasoner planned."""
    plans = tour.get("per_reasoner_plans") or []
    if not plans:
        return None
    fids: set[str] = set()
    nouns: set[str] = set()
    poses: list[tuple[float, float]] = []
    questions = 0
    for plan in plans:
        nouns.add(str(plan.get("target_noun") or "").strip().lower())
        questions += len(plan.get("questions") or [])
        for entry in plan.get("observations") or []:
            observation = entry.get("observation") or {}
            if observation.get("target_fid"):
                fids.add(str(observation["target_fid"]))
            pose = entry.get("resolved_pose") or {}
            if pose.get("x") is not None and pose.get("y") is not None:
                poses.append((float(pose["x"]), float(pose["y"])))
    return {
        "n_reasoners": len(plans),
        "fids": len(fids),
        "nouns": len(nouns),
        "observations": len(poses),
        "questions": questions,
        "stops": len(tour.get("stops") or []),
        "groups": {r: pose_groups(poses, r) for r in CLUSTER_RADII_M},
    }


def read_root(root: Path) -> list[dict]:
    """Every compiled turn under ``root`` that carries a reasoner plan."""
    recs = []
    for path in sorted(root.glob("*/compile/turn_*/tour.json")):
        try:
            tour = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rec = read_turn(tour)
        if rec is not None:
            recs.append(rec)
    return recs


def tally(recs: list[dict]) -> dict[int, dict[str, float]]:
    """Ensemble width -> mean of each count over that width's turns."""
    by_width: dict[int, list[dict]] = defaultdict(list)
    for rec in recs:
        by_width[rec["n_reasoners"]].append(rec)
    out: dict[int, dict[str, float]] = {}
    for width, group in by_width.items():
        row = {"turns": len(group)}
        for key in ("fids", "nouns", "observations", "questions", "stops"):
            row[key] = st.mean(r[key] for r in group)
        for radius in CLUSTER_RADII_M:
            row[f"groups_{radius:.0f}m"] = st.mean(r["groups"][radius] for r in group)
        out[width] = row
    return out


def render(table: dict[int, dict[str, float]]) -> None:
    radii = [f"groups_{r:.0f}m" for r in CLUSTER_RADII_M]
    header = ["reasoners", "turns", "fids", "nouns", *radii, "stops", "questions", "obs"]
    print("  ".join(f"{h:>11s}" for h in header))
    for width in sorted(table):
        row = table[width]
        cells = [f"{width:11d}", f"{int(row['turns']):11d}", f"{row['fids']:11.2f}", f"{row['nouns']:11.2f}"]
        cells += [f"{row[r]:11.2f}" for r in radii]
        cells += [f"{row['stops']:11.2f}", f"{row['questions']:11.1f}", f"{row['observations']:11.1f}"]
        print("  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    args = ap.parse_args(argv)
    recs: list[dict] = []
    for root in args.roots:
        recs += read_root(root)
    if not recs:
        print("no compiled turn carries a reasoner plan; nothing to count", file=sys.stderr)
        return 1
    render(tally(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
