#!/usr/bin/env python3
"""The graph's geometric checks per arm, and how they agree with the Examiner.

At every stop the sweep checks each alive Reasoner's leaf questions against
the graph (``worlds/search/reasoning/cross_pollinate.py``); each stop's
``stop_round.json`` keeps the records its sweep added (``sweep_records``).
In the No-Examiner arm these checks are the only verifier. Over every
scored episode's stops, in tour order:

  geometric tier   the sweep's own ``outcome``: a bearing ``match`` or a
                   ``sam_class_hit`` is a pass, a bearing ``miss`` or a
                   ``sam_class_miss`` a fail, and a relation it could not
                   parse or map to a bearing is ``no bearing``, counted over
                   every record and by ``attribute_axis``
  Examiner tier    on an observation's verdict, each resolved leaf is PASS,
                   FAIL or UNKNOWN as the verdict lists its text
  agreement        per episode and (candidate fid, question id), the last
                   geometric tier against the last Examiner tier, where both
                   exist; ``agree`` counts pass/PASS and fail/FAIL over the
                   pairs where neither is ``no bearing`` or UNKNOWN

An episode with no stop (an abort, a baseline) contributes nothing; a stop
record without ``sweep_records``, or with one that carries no ``outcome``,
is refused.

Usage:
  python -m benchmarks.citynav.analysis.verification <root> [<root> ...] [--episodes-of <root>]
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import load_env

GEOMETRIC = ("pass", "fail", "no bearing")
_TIER = {"match": "pass", "sam_class_hit": "pass", "miss": "fail", "sam_class_miss": "fail"}
EXAMINER = ("PASS", "FAIL", "UNKNOWN")


def stop_rounds(workdir: Path) -> Iterator[dict]:
    """The attempt's ``stop_round.json`` records, in compile turn and tour
    order."""
    for path in sorted(workdir.glob("compile/turn_*/stop_*/stop_round.json")):
        try:
            yield json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"{path}: unreadable stop record ({exc}); refusing") from exc


def geometric_tier(outcome: str) -> str:
    return _TIER.get(outcome, "no bearing")


def examiner_tiers(verdict: dict) -> dict[str, str]:
    """question id -> the verdict's tier for each leaf it resolved."""
    passed = {str(t).strip() for t in verdict.get("predicates_passed") or []}
    failed = {str(t).strip() for t in verdict.get("predicates_failed") or []}
    out = {}
    for leaf in verdict.get("resolved_leaves") or []:
        text = str(leaf.get("text") or "").strip()
        out[str(leaf.get("id"))] = "PASS" if text in passed else "FAIL" if text in failed else "UNKNOWN"
    return out


def read(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    geometric: Counter = Counter()
    by_axis: dict[str, Counter] = {}
    contingency = {g: dict.fromkeys(EXAMINER, 0) for g in GEOMETRIC}
    episodes = stops = 0
    for eid, a in scored.episodes.items():
        geo_last: dict[tuple[str, str], str] = {}
        exam_last: dict[tuple[str, str], str] = {}
        n_stops = 0
        for stop in stop_rounds(root / (a.row.get("workdir") or "")):
            n_stops += 1
            if not (isinstance(stop.get("sweep_records"), list)
                    and all("outcome" in r for r in stop["sweep_records"])):
                raise SystemExit(f"{root}: {eid} has a stop record without sweep_records or a sweep "
                                 "record without an outcome; its geometric checks were not recorded. Refusing")
            for r in stop["sweep_records"]:
                tier = geometric_tier(str(r["outcome"]))
                geometric[tier] += 1
                by_axis.setdefault(str(r["attribute_axis"]), Counter())[tier] += 1
                geo_last[(str(r["candidate_fid"]), str(r["question_id"]))] = tier
            for o in stop.get("observations_with_verdicts") or []:
                verdict = o.get("verdict") or {}
                for qid, tier in examiner_tiers(verdict).items():
                    exam_last[(str(verdict.get("candidate_fid")), qid)] = tier
        if n_stops:
            episodes += 1
            stops += n_stops
        for key in geo_last.keys() & exam_last.keys():
            contingency[geo_last[key]][exam_last[key]] += 1
    decisive = sum(contingency[g][e] for g in ("pass", "fail") for e in ("PASS", "FAIL"))
    return {
        "root": str(root),
        "selection": _rows.selection_line(scored),
        "episodes_with_stops": episodes,
        "stops": stops,
        "geometric": {t: geometric[t] for t in GEOMETRIC},
        "by_axis": {axis: {t: c[t] for t in GEOMETRIC} for axis, c in sorted(by_axis.items())},
        "paired": sum(sum(row.values()) for row in contingency.values()),
        "contingency": contingency,
        "agreement": {"n": decisive,
                      "agree": contingency["pass"]["PASS"] + contingency["fail"]["FAIL"]},
    }


def _rates(counts: dict) -> str:
    n = sum(counts.values())
    return "  ".join(f"{t} {_rows.pct(counts[t], n)}" for t in GEOMETRIC)


def render(r: dict) -> None:
    print(f"\n=== {r['root']} ===")
    print(r["selection"])
    print(f"geometric checks over {r['stops']} stops of {r['episodes_with_stops']} episodes: "
          f"{sum(r['geometric'].values())} records")
    print(f"  all: {_rates(r['geometric'])}")
    for axis, counts in r["by_axis"].items():
        print(f"  {axis}: {_rates(counts)}")
    print(f"paired with an Examiner tier: {r['paired']}")
    if r["paired"]:
        print(f"{'':>10} " + " ".join(f"{e:>8}" for e in EXAMINER))
        for g in GEOMETRIC:
            print(f"{g:>10} " + " ".join(f"{r['contingency'][g][e]:>8}" for e in EXAMINER))
    a = r["agreement"]
    print(f"agreement where both decide: {_rows.pct(a['agree'], a['n'])}")


def main(argv: list[str] | None = None) -> int:
    load_env()

    def show(reads, args, line):
        if line is not None:
            print(line)
        for r in reads:
            render(r)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: [read(root, only, allow_partial=args.allow_partial) for root in args.roots],
        show, roots_help="one run root per arm",
    )


if __name__ == "__main__":
    raise SystemExit(main())
