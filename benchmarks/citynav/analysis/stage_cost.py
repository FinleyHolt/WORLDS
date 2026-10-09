#!/usr/bin/env python3
"""Where an episode's model spend goes: tokens, requests and call-seconds per stage.

Read off each scored attempt's ``flight/llm/transcript.jsonl``, which records
every call the method made (``worlds.llm.http``): a ``params`` record once
per distinct parameter set, a ``request`` record (the caller's kind, the
params' sha, ``created_at`` before the POST) and, for a call that answered, a
``response`` record (``ts`` after it, and the serve's ``usage``). A call's
stage is read from its caller and params:

  interpret   a Reasoner call under the ``stage1_plan`` schema
  ground      any other Reasoner tool turn (Find / Inspect)
  ask         a Reasoner call under the ``stage2_tour_plan`` schema
  stop_round  a Reasoner tool turn offering ``record_evidence``
  examiner    an Examiner call
  judge       a Judge call
  compaction  a compaction-summary call
  other       anything else: every call a baseline makes

Per stage, over the scored episodes: the MEAN per episode of the answered
requests, their prompt and generated tokens, and their call-seconds (each
call's ``ts - created_at``, retries and backoff included; calls overlap, so
these sum to more than the episode's wall), and the TOTAL of calls with no
answer (cancelled, or failed after their retries), whose tokens the serve
never reported. An episode with no transcript counts zero in every mean. Each
episode's transcript totals are checked against its row's ``llm_usage`` and
the episodes that differ are counted.

Beside them, every compile turn's ``race.json``: per race (``interpret``,
``ground_and_ask``), the Reasoners launched, kept (the valid finishers the
race retained) and cancelled, and why the race ended.

The transcript is streamed one line at a time and only the open requests are
held, so memory stays flat. The parse is JSON-bound, about 200 MB of
transcript a second on one core: 1,000 episodes at 5 MB each read in under
half a minute, disk permitting.

Usage:
    python -m benchmarks.citynav.analysis.stage_cost <root> [<root> ...] [--episodes-of <root>]
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import load_env

STAGES = ("interpret", "ground", "ask", "stop_round", "examiner", "judge", "compaction", "other")
_BY_KIND = {"examiner": "examiner", "judge": "judge", "compactor": "compaction"}
_BY_SCHEMA = {"stage1_plan": "interpret", "stage2_tour_plan": "ask"}
TRANSCRIPT = Path("flight") / "llm" / "transcript.jsonl"


def stage_of(kind: str, params: dict) -> str:
    """The stage a call belongs to, from its caller's kind and its params."""
    if kind in _BY_KIND:
        return _BY_KIND[kind]
    if kind != "reasoner":
        return "other"
    schema = ((params.get("response_format") or {}).get("json_schema") or {}).get("name")
    if schema in _BY_SCHEMA:
        return _BY_SCHEMA[schema]
    tools = {(t.get("function") or {}).get("name") for t in params.get("tools") or []}
    if "record_evidence" in tools:
        return "stop_round"
    return "ground" if tools else "other"


def _zero() -> dict:
    return {"requests": 0, "prompt": 0, "completion": 0, "call_s": 0.0, "unanswered": 0}


def episode_spend(path: Path) -> dict[str, dict] | None:
    """One transcript's spend by stage, or ``None`` when there is none."""
    try:
        fh = path.open(encoding="utf-8")
    except OSError:
        return None
    spend = {stage: _zero() for stage in STAGES}
    params_by_sha: dict[str, dict] = {}
    pending: dict[str, tuple[str, float]] = {}
    with fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            kind = rec.get("kind")
            if kind == "params":
                params_by_sha[rec.get("sha")] = rec.get("params") or {}
            elif kind == "request":
                params = params_by_sha.get(rec.get("params_sha")) or {}
                stage = stage_of(str((rec.get("transport") or {}).get("kind") or ""), params)
                pending[rec.get("request_id")] = (stage, float(rec.get("created_at") or 0.0))
            elif kind == "response" and rec.get("request_id") in pending:
                stage, created = pending.pop(rec["request_id"])
                usage = (rec.get("response") or {}).get("usage")
                if not isinstance(usage, dict) or not usage:
                    pending[rec["request_id"]] = (stage, created)  # no usage: as unanswered
                    continue
                cell = spend[stage]
                cell["requests"] += 1
                cell["prompt"] += int(usage.get("prompt_tokens") or 0)
                cell["completion"] += int(usage.get("completion_tokens") or 0)
                cell["call_s"] += float(rec.get("ts") or created) - created
    for stage, _ in pending.values():
        spend[stage]["unanswered"] += 1
    return spend


def _races(workdir: Path, out: dict) -> None:
    for path in sorted(workdir.glob("compile/turn_*/race.json")):
        try:
            races = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for label, race in races.items():
            if not isinstance(race, dict):
                continue
            cell = out.setdefault(label, {"races": 0, "launched": 0, "kept": 0, "cancelled": 0,
                                          "reasons": {}})
            cell["races"] += 1
            cell["launched"] += int(race.get("n_launch") or 0)
            cell["kept"] += len(race.get("valid_durations_ms") or [])
            cell["cancelled"] += len(race.get("cancelled_indices") or [])
            reason = str(race.get("reason") or "unrecorded")
            cell["reasons"][reason] = cell["reasons"].get(reason, 0) + 1


def read(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """The stage split over ``root``'s scored episodes (module docstring)."""
    scored = _rows.load_scored(root, only, allow_partial=allow_partial)
    n = len(scored.episodes)
    if not n:
        raise SystemExit(f"{root}: no scored episode; refusing")
    totals = {stage: _zero() for stage in STAGES}
    races: dict[str, dict] = {}
    missing = mismatch = 0
    for a in scored.episodes.values():
        workdir = root / str(a.row.get("workdir") or "")
        spend = episode_spend(workdir / TRANSCRIPT)
        _races(workdir, races)
        if spend is None:
            missing += 1
            spend = {stage: _zero() for stage in STAGES}
        for stage, cell in spend.items():
            for key, value in cell.items():
                totals[stage][key] += value
        usage = a.row.get("llm_usage") or {}
        seen = (sum(c["requests"] for c in spend.values()), sum(c["prompt"] for c in spend.values()),
                sum(c["completion"] for c in spend.values()))
        booked = tuple(int(usage.get(k) or 0) for k in ("requests", "prompt_tokens", "completion_tokens"))
        mismatch += seen != booked
    stages = {stage: {**{k: v / n for k, v in cell.items() if k != "unanswered"},
                      "unanswered": cell["unanswered"]}
              for stage, cell in totals.items()}
    return {"root": str(root), "selection": _rows.selection_line(scored), "n": n,
            "stages": stages, "no_transcript": missing, "usage_mismatch": mismatch, "races": races}


def read_roots(roots: list[Path], only: set[str] | None = None, *,
               allow_partial: bool = False) -> list[dict]:
    return [read(root, only, allow_partial=allow_partial) for root in roots]


def render(r: dict) -> None:
    n, stages = r["n"], r["stages"]
    total_prompt = sum(c["prompt"] for c in stages.values()) or 1
    total_completion = sum(c["completion"] for c in stages.values()) or 1
    print(f"\n=== {r['root']} ===")
    print(r["selection"])
    print(f"per-episode means over {n} scored episodes (call-s: each call's request to answer; "
          "calls overlap); unanswered is a total")
    print(f"  {'stage':<11} {'requests':>9} {'input k':>9} {'generated k':>12} {'call-s':>9} "
          f"{'input %':>8} {'generated %':>12} {'unanswered':>11}")
    for stage, c in stages.items():
        print(f"  {stage:<11} {c['requests']:>9.1f} {c['prompt'] / 1000:>9.1f} "
              f"{c['completion'] / 1000:>12.1f} {c['call_s']:>9.1f} "
              f"{100 * c['prompt'] / total_prompt:>7.1f}% {100 * c['completion'] / total_completion:>11.1f}% "
              f"{c['unanswered']:>11}")
    print(f"transcripts: {n - r['no_transcript']} read, {r['no_transcript']} episodes without one; "
          f"{r['usage_mismatch']} episodes whose transcript totals differ from their row's llm_usage")
    for label, race in r["races"].items():
        k = race["races"]
        print(f"race {label}: {k} races, per race launched {race['launched'] / k:.1f}, "
              f"kept {race['kept'] / k:.1f}, cancelled {race['cancelled'] / k:.1f} "
              f"({_rows.histogram_text(race['reasons'])})")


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
        show, roots_help="run roots, each split in turn",
    )


if __name__ == "__main__":
    raise SystemExit(main())
