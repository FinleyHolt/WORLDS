"""One row per run root: the arms of a sweep side by side (Table III, Fig. 3a, 3b, 3d).

``run_report`` speaks for one root; a study reads several at once. This defines
no metric of its own. The read is ``rows.load_scored``; SR and OSR are the
rows' own bits; SPL, the no-commitment and crash counts, and the cost
statistics are ``run_report``'s (``spl``, ``outcome_counts``, ``cost``), so a
column here and the line ``run_report`` prints for the same root are one
number.

Per arm:

  arm        the root's name
  policy     ``method.policy`` from the run manifest (worlds, geonav, visa)
  K          the Reasoners launched / retained (``SEARCH_N_LAUNCH`` /
             ``SEARCH_STAGE2_KEEP_M`` from the manifest's arm flags), for a
             ``worlds`` arm only: a baseline launches no Reasoners, whatever
             flags its config inherits
  effort     ``method.reasoning_effort`` from the manifest
  n, selected  the episodes the arm scores, and the selection they must be
             (the manifest's, or ``--episodes-of``'s); a run that scores fewer
             is refused unless ``--allow-partial``
  SR OSR SPL Table I's metrics over the arm's scored episodes
  no-commit  episodes that committed nothing (Fig. 3a's 45/16/14/4 and 1)
  crashed    episodes the runner landed as scored failures
  input k, generated k   per-episode MEAN tokens over every scored episode
             (Table III), in thousands
  generated M  the arm's total generated tokens, in millions (Fig. 3d's text)
  requests   the per-episode MEDIAN model requests (Table III)
  worker h   the SUM of the arm's episode wall clocks (Table III)

``--episodes-of <root>`` restricts every arm to that root's scored episodes, so
the full run reads as Table III's control row on the shared 1,000.
``--frontier`` adds Fig. 3d's line: per policy, the rungs ordered by generated
tokens per episode, each with the best SR any rung reaches at or below that
spend. The success criterion is asserted identical across every root.
``--json`` prints the rows (and the frontier) as JSON.

Usage:
    python -m benchmarks.citynav.analysis.arm_table <root> [<root> ...] [--episodes-of <root>]
    python -m benchmarks.citynav.analysis.arm_table --frontier <rung roots> --episodes-of <root>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.run_report import (
    cost,
    outcome_counts,
    run_criterion,
    spl,
)
from benchmarks.citynav.paths import load_env

#: (key, header, format). ``None`` prints as ``--``: absent, not zero.
COLUMNS = (
    ("label", "arm", "{:<24}"),
    ("policy", "policy", "{:<7}"),
    ("K", "K", "{:>5}"),
    ("effort", "effort", "{:>14}"),
    ("n", "n", "{:>5}"),
    ("selected", "of", "{:>5}"),
    ("SR_pct", "SR%", "{:>5}"),
    ("OSR_pct", "OSR%", "{:>5}"),
    ("SPL", "SPL", "{:>5}"),
    ("no_commit", "no-commit", "{:>9}"),
    ("crashed", "crashed", "{:>7}"),
    ("input_k", "input k", "{:>9}"),
    ("generated_k", "generated k", "{:>11}"),
    ("generated_M", "generated M", "{:>11}"),
    ("requests", "requests", "{:>8}"),
    ("worker_h", "worker h", "{:>8}"),
)


def arm_row(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """One arm's row. An arm with no scored episode is reported with its
    counts and empty metrics, never skipped: in a sweep, a dead arm is the
    finding, and dropping its row would leave a table that looks complete."""
    read = _rows.load_scored(root, only, allow_partial=allow_partial)
    scored = read.metrics
    manifest = read.manifest
    method = manifest.get("method") or {}
    flags = manifest.get("search_env_flags") or {}
    launch, keep = flags.get("SEARCH_N_LAUNCH"), flags.get("SEARCH_STAGE2_KEEP_M")
    policy = method.get("policy")
    row: dict = {
        "root": str(root),
        "label": root.name,
        "policy": policy,
        "K": f"{launch}/{keep}" if policy == "worlds" and launch and keep else None,
        "effort": method.get("reasoning_effort"),
        "criterion": run_criterion(list(scored.values())) if scored else None,
        "n": len(scored),
        "selected": read.selected,
        "shortfall": read.shortfall,
        "infra": read.stats.infra,
        **dict.fromkeys(("SR_pct", "OSR_pct", "SPL", "no_commit", "crashed",
                         "input_k", "generated_k", "generated_M", "requests", "worker_h")),
    }
    if not scored:
        return row
    n = len(scored)
    outcomes = outcome_counts(read.episodes)
    c = cost(read.episodes)
    row.update({
        "SR_pct": round(100.0 * sum(1 for m in scored.values() if m.get("SR")) / n, 1),
        "OSR_pct": round(100.0 * sum(1 for m in scored.values() if m.get("OSR")) / n, 1),
        "SPL": round(spl(scored)[0], 3),
        "no_commit": outcomes["no_commit"],
        "crashed": outcomes["crashed"],
        "input_k": round(c.prompt_mean / 1000, 1),
        "generated_k": round(c.completion_mean / 1000, 1),
        "generated_M": round(c.completion_total / 1e6, 1),
        "requests": c.requests_median,
        "worker_h": round(c.worker_h),
    })
    return row


def table(roots: list[Path], only: set[str] | None = None, *,
          allow_partial: bool = False) -> list[dict]:
    """Every arm's row, in the order given, criterion-checked across the set."""
    rows = [arm_row(r, only, allow_partial=allow_partial) for r in roots]
    seen = {r["criterion"] for r in rows if r["criterion"] is not None}
    if len(seen) > 1:
        raise SystemExit(
            f"arm_table: these roots mix success criteria {sorted(seen)}. "
            "Arms scored under different masks answer different questions."
        )
    return rows


def frontier(rows: list[dict]) -> dict[str, list[dict]]:
    """Fig. 3d's line, per policy: the rungs that scored an episode, ordered by
    generated tokens per episode, each carrying the best SR any rung of that
    policy reaches at or below its spend."""
    out: dict[str, list[dict]] = {}
    for policy in dict.fromkeys(r["policy"] for r in rows):
        rungs = sorted(
            (r for r in rows if r["policy"] == policy and r["generated_k"] is not None),
            key=lambda r: (r["generated_k"], r["label"]),
        )
        best = None
        line = []
        for r in rungs:
            best = r["SR_pct"] if best is None else max(best, r["SR_pct"])
            line.append({"label": r["label"], "effort": r["effort"],
                         "generated_k": r["generated_k"], "SR_pct": r["SR_pct"],
                         "best_SR_pct": best})
        out[str(policy)] = line
    return out


def _cell(row: dict, key: str) -> str:
    value = row.get(key)
    if value is None:
        return "--"
    if key == "SPL":
        return f"{value:.3f}"  # run_report's precision
    if isinstance(value, float) and value.is_integer() and key == "requests":
        return str(int(value))
    return str(value)


def render(rows: list[dict], *, with_frontier: bool = False) -> None:
    seen = {r["criterion"] for r in rows if r["criterion"] is not None}
    print(f"criterion: {seen.pop() if seen else '--'}   arms: {len(rows)}")
    print("  ".join(fmt.format(head) for _, head, fmt in COLUMNS))
    for row in rows:
        print("  ".join(fmt.format(_cell(row, key)) for key, _, fmt in COLUMNS))
    for row in rows:
        if row["shortfall"]:
            print(f"*** PARTIAL (--allow-partial): {row['shortfall']} ***")
    if with_frontier:
        for policy, line in frontier(rows).items():
            print(f"\nfrontier, {policy}: best SR within a per-episode generated-token budget")
            for p in line:
                print(f"  {p['generated_k']:>9.1f}k  {p['label']:<24} effort {p['effort']!s:>14}  "
                      f"SR {p['SR_pct']:5.1f}%  best {p['best_SR_pct']:5.1f}%")


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path, help="run roots, one per arm")
    _rows.add_episodes_of(ap)
    ap.add_argument("--frontier", action="store_true",
                    help="add the best-SR-within-a-token-budget line per policy (Fig. 3d)")
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    only = _rows.episodes_of(args.episodes_of, allow_partial=args.allow_partial)
    rows = table(args.roots, only, allow_partial=args.allow_partial)
    if args.json:
        _rows.print_json({"arms": rows, "frontier": frontier(rows)} if args.frontier else rows)
        return 0
    if only is not None:
        print(_rows.restriction_line(only, args.episodes_of))
    render(rows, with_frontier=args.frontier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
