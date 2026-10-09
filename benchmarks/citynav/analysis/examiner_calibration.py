#!/usr/bin/env python3
"""Whether the Examiner's verdicts and confidence track the target's ring, per arm.

Over every scored episode's stops (``stop_round.json``), each Examiner
verdict on an observation of a ranked candidate, a fid some Reasoner ranks
in any of the episode's stop replies, is graded against whether the graded
object lies inside the success ring around the row's ``target_xy`` (the
manifest's ``success_radius_m``). A detected object is placed from the
attempt's ``run/graph.json``, a prior one at its cell centroid in the bake
(``candidate_coverage.place_prior``); one neither places is counted
unplaced and left out.

  verdict    PASS when it passed a predicate and failed none, FAIL when it
             failed one, else UNKNOWN; the inside-the-ring rate of each
  confidence the verdict's ``confidence`` in five bins of width 0.2 (1.0 in
             the last): per bin the verdicts, their mean confidence and
             their inside-the-ring rate

The No-Examiner arm grades nothing and reads as zero verdicts.

Usage:
  python -m benchmarks.citynav.analysis.examiner_calibration <root> [<root> ...] [--tiles DIR]
      [--episodes-of <root>]
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.candidate_coverage import place_prior
from benchmarks.citynav.analysis.verification import stop_rounds
from benchmarks.citynav.paths import load_env

TIERS = ("PASS", "FAIL", "UNKNOWN")
BINS = 5


def verdict_tier(verdict: dict) -> str:
    if verdict.get("predicates_failed"):
        return "FAIL"
    return "PASS" if verdict.get("predicates_passed") else "UNKNOWN"


def _detected(workdir: Path) -> dict:
    try:
        return json.loads((workdir / "run" / "graph.json").read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{workdir}/run/graph.json: unreadable ({exc}); refusing") from exc


def read(root: Path, only: set[str] | None, tiles: Path, *, allow_partial: bool = False) -> dict:
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    ring = scored.require_ring_m()
    tiers = {t: {"n": 0, "inside": 0} for t in TIERS}
    bins = [{"n": 0, "inside": 0, "confidence": 0.0} for _ in range(BINS)]
    unplaced = 0
    for a in scored.episodes.values():
        workdir = root / (a.row.get("workdir") or "")
        stops = list(stop_rounds(workdir))
        ranked = {
            str(c.get("target_fid"))
            for stop in stops
            for reply in (stop.get("replies") or {}).values()
            for c in reply.get("candidates") or []
        }
        verdicts = [o["verdict"] for stop in stops for o in stop.get("observations_with_verdicts") or []
                    if o.get("verdict") and str(o["verdict"].get("candidate_fid")) in ranked]
        if not verdicts:
            continue
        detected = _detected(workdir)
        target = a.row["target_xy"]
        for v in verdicts:
            fid = str(v["candidate_fid"])
            xy = detected[fid][:2] if fid in detected else place_prior(tiles, str(a.row.get("map_name") or ""), fid)
            if xy is None:
                unplaced += 1
                continue
            inside = int(math.dist(xy, target) <= ring)
            tier = tiers[verdict_tier(v)]
            tier["n"] += 1
            tier["inside"] += inside
            confidence = float(v.get("confidence") or 0.0)
            b = bins[min(int(confidence * BINS), BINS - 1)]
            b["n"] += 1
            b["inside"] += inside
            b["confidence"] += confidence
    return {
        "root": str(root),
        "selection": _rows.selection_line(scored),
        "ring_m": ring,
        "verdicts": sum(t["n"] for t in tiers.values()),
        "unplaced": unplaced,
        "by_verdict": tiers,
        "by_confidence": [
            {"bin": [i / BINS, (i + 1) / BINS], "n": b["n"], "inside": b["inside"],
             "mean_confidence": b["confidence"] / b["n"] if b["n"] else None}
            for i, b in enumerate(bins)
        ],
    }


def render(r: dict) -> None:
    print(f"\n=== {r['root']} ===")
    print(r["selection"])
    print(f"Examiner verdicts on ranked candidates: {r['verdicts']} placed, {r['unplaced']} unplaced; "
          f"inside the {r['ring_m']:g} m ring:")
    for t in TIERS:
        print(f"  {t:<8} {_rows.pct(r['by_verdict'][t]['inside'], r['by_verdict'][t]['n'])}")
    print(f"{'confidence':>12} {'verdicts':>9} {'mean':>6} {'inside':>16}")
    for b in r["by_confidence"]:
        mean = f"{b['mean_confidence']:.2f}" if b["n"] else "--"
        print(f"{b['bin'][0]:>5.1f}-{b['bin'][1]:<6.1f} {b['n']:>9} {mean:>6} "
              f"{_rows.pct(b['inside'], b['n']):>16}")


def main(argv: list[str] | None = None) -> int:
    load_env()
    from benchmarks.citynav import paths

    def add_args(ap):
        ap.add_argument("--tiles", type=Path, default=paths.tiles_dir(),
                        help="the bake prior fids are placed from (default: the runner's)")

    def show(reads, args, line):
        if line is not None:
            print(line)
        for r in reads:
            render(r)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: [read(root, only, args.tiles, allow_partial=args.allow_partial)
                            for root in args.roots],
        show, roots_help="one run root per arm", add_args=add_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
