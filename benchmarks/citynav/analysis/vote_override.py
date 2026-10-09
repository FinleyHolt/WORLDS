#!/usr/bin/env python3
"""How often the Judge overrides the Reasoners' plurality, and SR when it does, per arm.

A Reasoner's vote is its rank-0 candidate. Every scored episode the Judge
committed itself (``commit_path`` ``judge``) is placed in one stratum twice:
against the PRE-FLIGHT votes (each retained Reasoner's target binding,
``compile/turn_0000/finalized/r<i>.json``, read as the Judge reads a
Reasoner with no runtime ranking) and against the LATEST votes (the
committing pass's ``alive_reasoner_candidates``,
``flight/commit_decision.json``):

  plurality  the committed fid has the most votes (a tie for the most included)
  minority   it has votes, fewer than the most
  unvoted    no Reasoner's rank 0 names it
  no votes   no ranking on disk to read votes from

The override share is minority plus unvoted over the Judge's commits. SR is
each stratum's successes over its episodes. Commits a ladder tier made, and
episodes that committed nothing, are counted beside them. Each arm is labelled
by its launched/retained Reasoners (``SEARCH_LAUNCH_L``/``SEARCH_KEEP_M``). A baseline
arm has no Reasoners and no Judge, and is refused.

Usage:
    python -m benchmarks.citynav.analysis.vote_override <root> [<root> ...] [--episodes-of <root>]
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.candidate_coverage import preflight_rankings
from benchmarks.citynav.analysis.rows import commits_nothing, pct
from benchmarks.citynav.paths import load_env
from worlds.search.commit_decision import COMMIT_PATH_JUDGE, commit_decision_path

STRATA = ("plurality", "minority", "unvoted", "no votes")


def votes(by_reasoner: dict) -> Counter:
    """Each Reasoner's rank-0 fid, counted."""
    out: Counter = Counter()
    for ranked in (by_reasoner or {}).values():
        ranked = [c for c in ranked or [] if isinstance(c, dict) and c.get("target_fid")]
        if ranked:
            out[str(min(ranked, key=lambda c: int(c.get("rank") or 0))["target_fid"])] += 1
    return out


def stratum(fid: str, tally: Counter) -> str:
    """Where ``fid`` sits in ``tally`` (module docstring)."""
    if not tally:
        return "no votes"
    if not tally.get(fid):
        return "unvoted"
    return "plurality" if tally[fid] == max(tally.values()) else "minority"


def _latest(workdir: Path) -> dict:
    try:
        return json.loads(commit_decision_path(workdir).read_text()).get("alive_reasoner_candidates") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def read(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """The strata over ``root``'s scored episodes (restricted to ``only``)."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    policy = (scored.manifest.get("method") or {}).get("policy")
    if policy != "worlds":
        raise SystemExit(f"{root}: policy {policy} has no Reasoner votes or Judge; refusing")
    flags = scored.manifest.get("search_env_flags") or {}
    out = {"root": str(root), "selection": _rows.selection_line(scored),
           "K": f"{flags.get('SEARCH_LAUNCH_L')}/{flags.get('SEARCH_KEEP_M')}",
           "judge_commits": 0, "ladder_commits": 0, "no_commit": 0,
           "preflight": {s: {"n": 0, "SR": 0} for s in STRATA},
           "latest": {s: {"n": 0, "SR": 0} for s in STRATA}}
    for a in scored.episodes.values():
        row = a.row
        if commits_nothing(row) or _rows.is_crashed(row):
            out["no_commit"] += 1
            continue
        if row.get("commit_path") != COMMIT_PATH_JUDGE:
            out["ladder_commits"] += 1
            continue
        out["judge_commits"] += 1
        workdir = root / str(row.get("workdir") or "")
        fid = str(row.get("commit_fid") or "")
        success = bool(a.metrics.get("SR"))
        for key, tally in (("preflight", votes(preflight_rankings(workdir))),
                           ("latest", votes(_latest(workdir)))):
            cell = out[key][stratum(fid, tally)]
            cell["n"] += 1
            cell["SR"] += success
    return out


def read_roots(roots: list[Path], only: set[str] | None = None, *,
               allow_partial: bool = False) -> list[dict]:
    return [read(root, only, allow_partial=allow_partial) for root in roots]


def render(r: dict) -> None:
    n = r["judge_commits"]
    print(f"\n=== {r['root']} (K = {r['K']}) ===")
    print(r["selection"])
    print(f"Judge commits {n}; ladder commits {r['ladder_commits']}; "
          f"no commit or crashed {r['no_commit']}")
    for key, label in (("preflight", "pre-flight"), ("latest", "latest")):
        strata = r[key]
        overrode = strata["minority"]["n"] + strata["unvoted"]["n"]
        print(f"against the {label} votes: overrode the plurality {pct(overrode, n)}")
        for s in STRATA:
            print(f"  {s:<10} {strata[s]['n']:>6}  SR {pct(strata[s]['SR'], strata[s]['n'])}")


def main(argv: list[str] | None = None) -> int:
    load_env()

    def show(reads, args, line):
        if line is not None:
            print(line)
        for r in reads:
            render(r)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: read_roots(args.roots, only, allow_partial=args.allow_partial),
        show, roots_help="run roots, one per arm",
    )


if __name__ == "__main__":
    raise SystemExit(main())
