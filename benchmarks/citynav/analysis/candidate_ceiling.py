#!/usr/bin/env python3
"""Was the true target inside the candidate set the reasoners ranked?

SR asks whether the Judge picked the right object. This asks the prior
question: was the right object ever available to pick. For each episode it
collects every ``target_fid`` the reasoners kept alive at judge time
(``flight/commit_decision.json``: ``alive_reasoner_candidates``, the Judge's own
``decision``, and the ``runtime_examiner_verdicts`` the Examiner actually saw),
places each one, and tests the ring against the episode's ``target_xy``.

The gap between this ceiling and SR is the share of episodes the system could
have won by ranking better, with the tour and the perception it already had.

Placement. A prior fid is ``<class>_<index>`` into the bake's
``<map>_features.json``, placed at its cell centroid through the bake's own
grid convention, ``world = (x_min + (col+0.5)*cell, y_min + (row+0.5)*cell)``,
which reproduces the coordinates the Judge was shown.

WHAT THIS DOES NOT COVER: runtime ``detected_*`` fids. Their positions live in
the flight's runtime graph, which a run only persists under
SEARCH_DUMP_COMMIT_STATE. Without that dump a detected candidate cannot be
placed offline, so it is counted as unplaced and never as a miss. The ceiling
reported here is therefore a LOWER BOUND, tight only to the degree the
unplaced share is small. The reader prints that share; read it before quoting
the ceiling.

Vacuity floor, both fatal: some episode must carry a judge decision, and some
candidate must place, else the ceiling is 0 by construction rather than by
measurement.

Usage:
  python -m benchmarks.citynav.analysis.candidate_ceiling <root>... [--radius 20]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from benchmarks.citynav.analysis.rows import load_attempts
from worlds.search.commit_decision import commit_decision_path

RING_M = 20.0
FID = re.compile(r"^([a-z_]+)_(\d+)$")


@lru_cache(maxsize=64)
def _tile(tiles: Path, map_name: str) -> tuple[dict, dict]:
    feats = json.loads((tiles / f"{map_name}_features.json").read_text())
    meta = json.loads((tiles / f"{map_name}_meta.json").read_text())
    return feats, meta


def _place(tiles: Path, map_name: str, fid: str) -> tuple[float, float] | None:
    """World metres for a prior fid, or None when it is not a placeable prior."""
    m = FID.match(fid or "")
    if not m:
        return None
    cls, idx = m.group(1), int(m.group(2))
    try:
        feats, meta = _tile(tiles, map_name)
    except FileNotFoundError:
        return None
    rows = feats.get(cls)
    if not rows or idx >= len(rows):
        return None
    f = rows[idx]
    if f.get("centroid_col") is None or f.get("centroid_row") is None:
        return None
    b, cell = meta["bounds"], meta["cell_size_m"]
    return (
        b["x_min"] + (f["centroid_col"] + 0.5) * cell,
        b["y_min"] + (f["centroid_row"] + 0.5) * cell,
    )


def _judge_path(root: Path, workdir: str) -> Path | None:
    """The episode's commit decision, under the root or under a union's lanes."""
    direct = commit_decision_path(root / workdir)
    if direct.is_file():
        return direct
    for lane in sorted(root.glob("lane*")):
        p = commit_decision_path(lane / workdir)
        if p.is_file():
            return p
    return None


def _candidate_fids(jd: Path | None) -> set[str]:
    if jd is None:
        return set()
    d = json.loads(jd.read_text())
    fids: set[str] = set()
    for ranked in (d.get("alive_reasoner_candidates") or {}).values():
        for c in ranked or []:
            if c.get("target_fid"):
                fids.add(c["target_fid"])
    for v in d.get("runtime_examiner_verdicts") or []:
        for key in ("candidate_fid", "target_fid"):
            if v.get(key):
                fids.add(v[key])
    if (d.get("decision") or {}).get("target_fid"):
        fids.add(d["decision"]["target_fid"])
    return fids


def read(root: Path, tiles: Path, radius: float) -> dict:
    attempts, _ = load_attempts(root)
    n = judged = hit = sr = 0
    placed = unplaced = 0
    for a in attempts.values():
        if a.metrics.get("SR") is None:
            continue
        n += 1
        fids = _candidate_fids(_judge_path(root, a.row.get("workdir") or ""))
        if not fids:
            continue
        # SR is summed over the SAME episodes the ceiling is read on, so the
        # headroom is a difference on one subset rather than across two.
        judged += 1
        sr += int(a.metrics["SR"])
        target = a.row.get("target_xy")
        best = None
        for f in fids:
            xy = _place(tiles, a.row.get("map_name") or "", f)
            if xy is None:
                unplaced += 1
                continue
            placed += 1
            d = math.dist(xy, target)
            best = d if best is None else min(best, d)
        if best is not None and best <= radius:
            hit += 1
    if not judged:
        raise SystemExit(f"{root}: no episode carries a judge decision; refusing.")
    if not placed:
        raise SystemExit(f"{root}: no candidate placed against the bake; refusing.")
    return {
        "root": root.name,
        "n": n,
        "judged": judged,
        "sr": sr,
        "ceiling": hit,
        "placed": placed,
        "unplaced": unplaced,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--tiles", type=Path, default=Path("tiles/citynav_2m_osmv3_v1"))
    ap.add_argument("--radius", type=float, default=RING_M)
    args = ap.parse_args()

    print(f"candidate-set ceiling, ring {args.radius:.0f} m, prior fids placed from {args.tiles}")
    print(f"{'root':44} {'judged':>7} {'SR':>14} {'ceiling':>14} {'headroom':>9} {'unplaced':>9}")
    print("SR and ceiling are both over the judged episodes, so headroom is one subset.")
    for root in args.roots:
        r = read(root, args.tiles, args.radius)
        j = r["judged"]
        psr, pc = 100 * r["sr"] / j, 100 * r["ceiling"] / j
        share = 100 * r["unplaced"] / max(1, r["placed"] + r["unplaced"])
        print(
            f"{r['root'][:44]:44} {j:>7} {r['sr']:>5} {psr:>7.1f}%"
            f" {r['ceiling']:>5} {pc:>7.1f}% {pc - psr:>+8.1f} {share:>8.1f}%"
        )


if __name__ == "__main__":
    main()
