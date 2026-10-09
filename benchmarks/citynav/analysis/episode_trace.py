#!/usr/bin/env python3
"""One episode's search, number by number (Fig. 4).

Read off the attempt ``rows`` picks as the episode's result:

  pre-flight   the Reasoners launched (``race.json``'s ``interpret``
               ``n_launch``, else its ``ground_and_ask`` ``n_launch``, else
               the finalized records), the ones retained,
               each retained Reasoner's ranking (its target binding's
               candidates, ``candidate_coverage.preflight_rankings``) and the
               rank-0 votes
  tours        every compile turn's requested map objects (the distinct
               ``target_fid`` its plans request, anchors included) and stops
  Examiner     per graded candidate at every stop (``stop_round.json``): its
               PASS / FAIL / UNKNOWN counts and confidence
  Judge        every pass (``flight/judge/extension_<n>.json``), numbered
               from 1 in order: its terminal,
               the fid it named or the objects it asked to revisit, the
               rank-0 votes it read, and the tier that answered
  commit       the committed fid, its tier, where it grounds and its
               distance to the target
  distances    every candidate named above, to the target, in metres: placed
               from any Judge pass's ``candidate_world_xy`` or the commit,
               else, for a prior fid, from the bake (``--tiles``); ``None``
               when it cannot be placed

Usage:
    python -m benchmarks.citynav.analysis.episode_trace <root> <episode_id> [--tiles DIR] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.candidate_coverage import place_prior, preflight_rankings
from benchmarks.citynav.analysis.run_report import judge_passes
from benchmarks.citynav.analysis.vote_override import votes
from benchmarks.citynav.paths import load_env
from worlds.search.commit_decision import commit_decision_path


def _json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _turns(workdir: Path) -> list[tuple[int, Path]]:
    return sorted((int(p.name.split("_")[1]), p) for p in (workdir / "compile").glob("turn_*") if p.is_dir())


def trace(root: Path, eid: str, tiles: Path) -> dict:
    """Every Fig. 4 number of episode ``eid`` under ``root`` (module docstring)."""
    picked, _ = _rows.load_attempts(root, {eid})
    if eid not in picked:
        raise SystemExit(f"{root}: no attempt of {eid} in its ledger; refusing")
    a = picked[eid]
    row, workdir = a.row, root / str(a.row.get("workdir") or "")
    target = row.get("target_xy")

    rankings = preflight_rankings(workdir)
    race = _json(workdir / "compile" / "turn_0000" / "race.json")
    launched = ((race.get("interpret") or {}).get("n_launch") or (race.get("ground_and_ask") or {}).get("n_launch")
                or len(list((workdir / "compile" / "turn_0000" / "finalized").glob("r*.json"))))
    preflight = {"launched": launched, "retained": sorted(rankings), "votes": dict(votes(rankings)),
                 "rankings": {str(rid): [c["target_fid"] for c in cands] for rid, cands in rankings.items()}}

    tours, examiner = [], []
    for n, turn in _turns(workdir):
        tour = _json(turn / "tour.json")
        if tour:
            fids = {str((o.get("observation") or {}).get("target_fid"))
                    for plan in tour.get("per_reasoner_plans") or [] for o in plan.get("observations") or []
                    if (o.get("observation") or {}).get("target_fid")}
            tours.append({"turn": n, "objects": len(fids), "stops": len(tour.get("stops") or [])})
        for stop in sorted(turn.glob("stop_*/stop_round.json")):
            for ov in _json(stop).get("observations_with_verdicts") or []:
                v = ov.get("verdict") or {}
                if not v:  # the Examiner graded nothing at this observation
                    continue
                examiner.append({
                    "turn": n, "stop": stop.parent.name,
                    "fid": v.get("candidate_fid"),
                    "passed": len(v.get("predicates_passed") or []),
                    "failed": len(v.get("predicates_failed") or []),
                    "unknown": len(v.get("predicates_unknown") or []),
                    "confidence": v.get("confidence"), "satisfying_fid": v.get("satisfying_fid"),
                })

    logged: dict = {}
    judge = []
    for n, (_, path) in enumerate(judge_passes(workdir), start=1):
        record = _json(path)
        logged.update({f: xy for f, xy in (record.get("candidate_world_xy") or {}).items() if xy})
        decision = record.get("decision") or {}
        judge.append({
            "pass": n, "terminal": decision.get("terminal"), "target_fid": decision.get("target_fid"),
            "revisit": [str(v.get("target_fid")) for v in decision.get("viewpoints_to_revisit") or []
                        if isinstance(v, dict)],
            "votes": dict(votes(record.get("alive_reasoner_candidates"))),
            "commit_path": decision.get("commit_path"),
        })
    commit_xy = ((_json(commit_decision_path(workdir)).get("decision") or {}).get("world_xy_resolved"))
    fid = row.get("commit_fid")
    if fid and commit_xy:
        logged[fid] = commit_xy

    def distance(f: str) -> float | None:
        xy = logged.get(f) or place_prior(tiles, str(row.get("map_name") or ""), f)
        return round(math.dist(xy, target), 1) if xy is not None and target else None

    named = ({f for r in preflight["rankings"].values() for f in r} | {e["fid"] for e in examiner if e["fid"]}
             | {f for j in judge for f in (*j["votes"], *j["revisit"], j["target_fid"]) if f}
             | ({fid} if fid else set()))
    return {
        "root": str(root), "episode_id": eid, "map_name": row.get("map_name"), "target_xy": target,
        "status": row.get("status"),
        "metrics": {k: a.metrics.get(k) for k in ("SR", "OSR", "sr_pred", "NE", "steps_taken")},
        "preflight": preflight, "tours": tours, "examiner": examiner, "judge": judge,
        "commit": {"fid": fid, "commit_path": row.get("commit_path"), "xy": commit_xy,
                   "distance_m": distance(fid) if fid else None},
        "distances": {f: distance(f) for f in sorted(named)},
    }


def render(t: dict) -> None:
    d = t["distances"]

    def at(f) -> str:
        return f"{f} ({d[f]:g} m)" if d.get(f) is not None else f"{f} (unplaced)"

    p, m = t["preflight"], t["metrics"]
    print(f"=== {t['episode_id']} ({t['map_name']}) under {t['root']} ===")
    print(f"target {t['target_xy']}  status {t['status']}  " + "  ".join(f"{k}={v}" for k, v in m.items()))
    print(f"pre-flight votes (rank 0 of {len(p['retained'])} retained of {p['launched']} launched): "
          + _rows.histogram_text(p["votes"]))
    for rid, ranking in p["rankings"].items():
        print(f"  r{rid}: " + ", ".join(at(f) for f in ranking))
    for tour in t["tours"]:
        print(f"turn {tour['turn']}: {tour['objects']} requested map objects, {tour['stops']} stops")
    for e in t["examiner"]:
        print(f"Examiner at turn {e['turn']} {e['stop']}: {e['fid']} PASS {e['passed']} FAIL {e['failed']} "
              f"UNKNOWN {e['unknown']} (confidence {e['confidence'] or 0:.2f})"
              + (f" satisfied by {e['satisfying_fid']}" if e["satisfying_fid"] else ""))
    for j in t["judge"]:
        named = (f"revisit {', '.join(at(f) for f in j['revisit'])}" if j["revisit"]
                 else at(j["target_fid"]) if j["target_fid"] else "no fid")
        print(f"Judge pass {j['pass']}: {j['terminal']} {named}; votes read "
              f"{_rows.histogram_text(j['votes'])}" + (f"; via {j['commit_path']}" if j["commit_path"] else ""))
    c = t["commit"]
    print(f"commit: {at(c['fid']) if c['fid'] else 'none'} via {c['commit_path']}")


def main(argv: list[str] | None = None) -> int:
    load_env()
    from benchmarks.citynav import paths

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="the run root")
    ap.add_argument("episode_id", help="the episode, as the ledger names it")
    ap.add_argument("--tiles", type=Path, default=paths.tiles_dir(),
                    help="the bake prior fids are placed from (default: the runner's)")
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    t = trace(args.root, args.episode_id, args.tiles)
    if args.json:
        _rows.print_json(t)
    else:
        render(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
