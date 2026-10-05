#!/usr/bin/env python3
"""Candidate coverage and shared sensing across the Reasoner-count arms (Table II).

One row per arm, every row over the same episodes: those every arm scored AND,
in every arm, produced a plan and a Judge record. For each, read from the
attempt the ledger scores (``rows.load_attempts``), never from another attempt
directory:

  requested map objects  the distinct ``observation.target_fid`` the retained
                         Reasoners' plans request in the INITIAL tour,
                         ``compile/turn_0000/tour.json``; anchors count as well
                         as candidate targets
  sensing stops          the initial tour's ``stops``
  candidate coverage     whether any Reasoner-ranked candidate at adjudication
                         (``alive_reasoner_candidates`` in the last Judge pass,
                         ``flight/judge/extension_<n>.json`` with the highest
                         n) lies inside the target's ring

Objects and stops are means over the paired episodes. Coverage is positional,
not object identity, and a lower bound: a candidate is placed from the Judge
record's own ``candidate_world_xy`` when the runner logged one, else, for a
prior fid ``<category>_<i>``, at its cell centroid in the bake's
``<map>_features.json`` (``world = min + (index + 0.5) * cell``, the
coordinates the Judge was shown). An episode with no placed candidate inside
the ring and at least one candidate it cannot place is unresolved and counts
as uncovered; the share is printed beside the coverage.

Each arm's label is its retained Reasoner count, ``SEARCH_STAGE2_KEEP_M`` in
the run manifest's arm flags.

Usage:
  python -m benchmarks.citynav.analysis.candidate_coverage <k1> <k2> <k4> <k8> [--tiles DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from benchmarks.citynav.analysis.rows import load_attempts
from benchmarks.citynav.analysis.run_report import read_manifest

RING_M = 20.0
_PRIOR_FID = re.compile(r"^([a-z_]+)_(\d+)$")
_PASS = re.compile(r"^extension_(\d+)\.json$")


@lru_cache(maxsize=128)
def _tile(tiles: Path, map_name: str) -> tuple[dict, dict] | None:
    try:
        feats = json.loads((tiles / f"{map_name}_features.json").read_text())
        meta = json.loads((tiles / f"{map_name}_meta.json").read_text())
    except (OSError, ValueError):
        return None
    return feats, meta


def place_prior(tiles: Path, map_name: str, fid: str) -> tuple[float, float] | None:
    """World metres for a prior fid ``<category>_<i>``, or ``None``."""
    m = _PRIOR_FID.match(fid or "")
    if not m or fid.startswith("detected_"):
        return None
    tile = _tile(tiles, map_name)
    if tile is None:
        return None
    feats, meta = tile
    rows = feats.get(m.group(1)) or []
    idx = int(m.group(2))
    if idx >= len(rows):
        return None
    f = rows[idx]
    if f.get("centroid_col") is None or f.get("centroid_row") is None:
        return None
    b, cell = meta["bounds"], float(meta["cell_size_m"])
    return (
        b["x_min"] + (float(f["centroid_col"]) + 0.5) * cell,
        b["y_min"] + (float(f["centroid_row"]) + 0.5) * cell,
    )


def initial_tour(workdir: Path) -> dict | None:
    """``{objects, stops}`` from the initial tour, or ``None`` with no plan."""
    try:
        tour = json.loads((workdir / "compile" / "turn_0000" / "tour.json").read_text())
    except (OSError, ValueError):
        return None
    plans = tour.get("per_reasoner_plans") or []
    if not plans:
        return None
    fids = {
        str((entry.get("observation") or {}).get("target_fid"))
        for plan in plans
        for entry in plan.get("observations") or []
        if (entry.get("observation") or {}).get("target_fid")
    }
    return {"objects": len(fids), "stops": len(tour.get("stops") or [])}


def last_judge_pass(workdir: Path) -> dict | None:
    """The Judge's last pass on disk (highest extension index), or ``None``."""
    passes = []
    for p in (workdir / "flight" / "judge").glob("extension_*.json"):
        m = _PASS.match(p.name)
        if m:
            passes.append((int(m.group(1)), p))
    if not passes:
        return None
    try:
        record = json.loads(max(passes)[1].read_text())
    except (OSError, ValueError):
        return None
    return record if "alive_reasoner_candidates" in record else None


def coverage(record: dict, row: dict, tiles: Path, radius: float) -> str:
    """``covered``, ``uncovered`` or ``unresolved`` for one episode's Judge pass."""
    fids = {
        str(c["target_fid"])
        for ranked in (record.get("alive_reasoner_candidates") or {}).values()
        for c in ranked or []
        if c.get("target_fid")
    }
    logged = record.get("candidate_world_xy") or {}
    target = row["target_xy"]
    unplaced = False
    for fid in sorted(fids):
        xy = logged.get(fid) or place_prior(tiles, str(row.get("map_name") or ""), fid)
        if xy is None:
            unplaced = True
        elif math.dist(xy, target) <= radius:
            return "covered"
    return "unresolved" if unplaced else "uncovered"


def read_arm(root: Path) -> tuple[set[str], dict[str, tuple[dict, dict, dict]]]:
    """``(scored episodes, episode -> (row, initial tour, last Judge pass))``,
    the second over the scored episodes with both a plan and a Judge record."""
    picked, _ = load_attempts(root)
    scored: set[str] = set()
    ready = {}
    for eid, a in picked.items():
        if a.metrics.get("SR") is None:
            continue
        scored.add(eid)
        if not a.row.get("workdir"):
            continue
        workdir = root / a.row["workdir"]
        tour, record = initial_tour(workdir), last_judge_pass(workdir)
        if tour is not None and record is not None:
            ready[eid] = (a.row, tour, record)
    return scored, ready


def table(roots: list[Path], tiles: Path, radius: float = RING_M) -> dict:
    """Table II over the episodes every arm planned and judged."""
    arms = {root: read_arm(root) for root in roots}
    shared = set.intersection(*(scored for scored, _ in arms.values()))
    paired = sorted(set.intersection(*(set(ready) for _, ready in arms.values())) & shared)
    if not paired:
        raise SystemExit("no episode has a plan and a Judge record in every arm; refusing")
    rows = []
    for root, (_, arm) in arms.items():
        flags = read_manifest(root).get("search_env_flags") or {}
        cov = [coverage(arm[e][2], arm[e][0], tiles, radius) for e in paired]
        rows.append({
            "root": root.name,
            "K": flags.get("SEARCH_STAGE2_KEEP_M"),
            "planned_and_judged": len(arm),
            "objects": sum(arm[e][1]["objects"] for e in paired) / len(paired),
            "stops": sum(arm[e][1]["stops"] for e in paired) / len(paired),
            "covered": cov.count("covered"),
            "unresolved": cov.count("unresolved"),
        })
    return {"shared": len(shared), "paired": len(paired), "arms": rows}


def render(t: dict) -> None:
    n = t["paired"]
    print(f"Table II over the {n} episodes every arm planned and judged "
          f"(of {t['shared']} every arm scored)")
    print(f"{'K':>3}  {'arm':<28} {'objects':>8} {'stops':>6} {'coverage':>9} {'unresolved':>11}")
    for r in t["arms"]:
        print(f"{r['K'] or '?':>3}  {r['root'][:28]:<28} {r['objects']:>8.2f} {r['stops']:>6.2f} "
              f"{100 * r['covered'] / n:>8.1f}% {100 * r['unresolved'] / n:>10.1f}%")


def main(argv: list[str] | None = None) -> int:
    from benchmarks.citynav import paths

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path, help="one run root per arm")
    ap.add_argument("--tiles", type=Path, default=paths.TILES_DIR,
                    help="the bake prior fids are placed from (default: the runner's)")
    ap.add_argument("--radius", type=float, default=RING_M)
    args = ap.parse_args(argv)
    render(table(args.roots, args.tiles, args.radius))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
