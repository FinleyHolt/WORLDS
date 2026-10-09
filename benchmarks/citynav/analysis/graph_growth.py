#!/usr/bin/env python3
"""How the runtime graph grows over the sweep, per arm.

Every scored episode but a crash counts. Its row's ``metrics.detected_nodes`` is the
detected nodes in the graph at the episode's end; its
``metrics.detected_nodes_by_stop`` lists the count after each fold, in fold
order. An episode that folded no frame (a pre-flight abort, a baseline)
has no per-stop list and ends at its row's count. A crash's row records
no graph, so a crash is left out of both and counted apart.

  by stop        at stop index i, the mean count over the episodes that
                 folded at least i + 1 frames, and how many those are
  at the end     the mean, median and maximum count over every scored
                 episode but the crashes, the histogram (count -> episodes), and the
                 detected nodes by class over those episodes, read off each
                 attempt's ``run/graph.json`` (``{fid: [x, y, class]}``)

Usage:
  python -m benchmarks.citynav.analysis.graph_growth <root> [<root> ...] [--episodes-of <root>]
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import load_env


def detected_graph(workdir: Path) -> dict:
    """The attempt's ``run/graph.json``, ``{fid: [x, y, class]}``; empty when
    the attempt wrote none (it folded no frame)."""
    try:
        return json.loads((workdir / "run" / "graph.json").read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{workdir}/run/graph.json: unreadable ({exc}); refusing") from exc


def read(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """One arm's panel over ``root``'s scored episodes; refuses a row
    without ``metrics.detected_nodes``, which every row the runner lands
    carries."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    end: list[int] = []
    by_stop: list[list[int]] = []
    crashed = 0
    by_class: Counter = Counter()
    for eid, m in scored.metrics.items():
        if _rows.is_crashed(scored.episodes[eid].row):
            crashed += 1
            continue
        if not isinstance(m.get("detected_nodes"), int):
            raise SystemExit(f"{root}: {eid} carries no metrics.detected_nodes; refusing")
        end.append(m["detected_nodes"])
        workdir = scored.episodes[eid].row.get("workdir")
        if workdir:
            by_class.update(str(node[2]) for node in detected_graph(root / workdir).values())
        for i, n in enumerate(m.get("detected_nodes_by_stop") or []):
            if i == len(by_stop):
                by_stop.append([])
            by_stop[i].append(int(n))
    return {
        "root": str(root),
        "selection": _rows.selection_line(scored),
        "episodes": len(end),
        "crashed_left_out": crashed,
        "end": {
            "mean": statistics.fmean(end) if end else None,
            "median": statistics.median(end) if end else None,
            "max": max(end, default=None),
            "histogram": {str(k): v for k, v in sorted(Counter(end).items())},
        },
        "by_class": dict(sorted(by_class.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_stop": [{"stop": i, "episodes": len(ns), "mean": statistics.fmean(ns)}
                    for i, ns in enumerate(by_stop)],
    }


def render(r: dict) -> None:
    print(f"\n=== {r['root']} ===")
    print(r["selection"])
    e = r["end"]
    if not r["episodes"]:
        print("no scored episode")
        return
    print(f"detected nodes at the end over {r['episodes']} episodes ({r['crashed_left_out']} crashed left out): "
          f"mean {e['mean']:.2f}, "
          f"median {e['median']:g}, max {e['max']}")
    print("  histogram (nodes: episodes): "
          + ", ".join(f"{k}: {v}" for k, v in e["histogram"].items()))
    print("  by class: " + (", ".join(f"{c} {n}" for c, n in r["by_class"].items()) or "none"))
    print(f"{'stop':>5} {'episodes':>9} {'mean nodes':>11}")
    for s in r["by_stop"]:
        print(f"{s['stop']:>5} {s['episodes']:>9} {s['mean']:>11.2f}")


def main(argv: list[str] | None = None) -> int:
    load_env()

    def show(panels, args, line):
        if line is not None:
            print(line)
        for r in panels:
            render(r)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: [read(root, only, allow_partial=args.allow_partial) for root in args.roots],
        show, roots_help="one run root per arm",
    )


if __name__ == "__main__":
    raise SystemExit(main())
