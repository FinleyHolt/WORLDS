"""The headline report for one run root: Table I's SR, OSR and SPL, and what sits behind them.

The per-episode record is the ledger row (``episodes.jsonl``, read through
``rows.load_scored``); its ``metrics`` dict carries the runner's own ``SR``
and ``OSR``, which are never recomputed from poses. Which attempt represents
an episode is ``rows``'s rule (the first fully complete attempt by start
time), and every figure is over the episodes ``rows`` scores.

Beside the headline it prints, each on its own line: the episodes that
aborted before takeoff (no commit, never flew) and the episodes that crashed,
both scored as failures; SR given entry (``conversion(SR|OSR)``); the
commit-tier histogram; SR by selected-node provenance; the cost block
(``Cost``); and what the transport, the segmenter and the round deadline
cost without failing an episode (:func:`transport_costs`), with SR over the
episodes they left alone.

``--episodes-of <root>`` reports one run over another run's scored episodes,
so the full run reads on the 1,000 episodes an arm drew, and every figure is
over that one set. A run that scores fewer episodes than it selected is
refused unless ``--allow-partial`` (``rows.load_scored``). ``--json`` prints
the same numbers as JSON.

Usage:
    python -m benchmarks.citynav.analysis.run_report <root> [<root> ...]
    python -m benchmarks.citynav.analysis.run_report <full root> --episodes-of <arm root>
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.rows import pct
from benchmarks.citynav.paths import load_env


def run_criterion(metrics: list[dict]) -> str:
    """The one criterion these rows were scored under.

    Read off the rows (``record.ledger_row`` stamps ``success_criterion`` on
    every row it writes). A row without the stamp was not written by this
    runner, and rows that disagree are two runs merged into one tree: either
    refuses, because no single SR speaks for them.
    """
    seen = {m.get("success_criterion") for m in metrics}
    if None in seen:
        raise SystemExit(
            "a scored row carries no success_criterion: these rows were not "
            "written by benchmarks.citynav.run.record"
        )
    if len(seen) > 1:
        raise SystemExit(
            f"run mixes success criteria {sorted(seen)}: these rows were not "
            "all scored on the same mask, so no single SR speaks for them. "
            "Split the run tree by criterion and report each."
        )
    return seen.pop()


def criterion_label(criterion: str, ring_m: float | None) -> str:
    """How a criterion prints, with the ring the manifest records."""
    if criterion != "ring":
        return criterion
    radius = f"{ring_m:g} m" if ring_m is not None else "unrecorded-radius"
    return f"the {radius} ring on the drone's final replay pose"


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _local_bake_dir(resolved: str | None) -> Path | None:
    """This repo's copy of the tiles dir a run recorded flying.

    ``tiles_dir_resolved`` is absolute on the machine that flew the run, so
    the longest tail of it that is a directory here is the local copy --
    ``/scratch/<user>/WORLDS/tiles/citynav_2m_osmv3_v1`` resolves to
    ``tiles/citynav_2m_osmv3_v1``. Longest tail first, so a run under
    ``.../tiles`` cannot match a shorter unrelated path.
    """
    if not resolved:
        return None
    parts = PurePosixPath(resolved).parts
    for i in range(1, len(parts)):
        cand = _REPO_ROOT.joinpath(*parts[i:])
        if cand.is_dir():
            return cand
    return None


#: The inputs besides the bake a run is scored against, as ``inputs_section``
#: stamps them: the episode split, the answer key, and the ortho rasters.
_INPUT_KEYS = (
    ("split_sha256", "split"),
    ("answer_key_sha256", "answer key"),
    ("ortho_rasters", "ortho rasters"),
)


def bake_line(root: Path) -> str:
    """One line saying whether this run's inputs are the ones on disk now.

    Names cannot tell two bakes of one block set apart; content can. The
    manifest's ``perception.bake_sha256`` is compared against this checkout's
    copy of the tiles dir the run recorded resolving (``tiles_dir_resolved``),
    else the default bake; its ``inputs`` (the split's and the answer key's
    sha256, each ortho raster's name and size) against the same files here.
    ``verified`` means every one matches. Never raises: a missing stamp or a
    missing local file is reported as unverified or unknown, never as a pass.
    """
    from benchmarks.citynav import paths
    from benchmarks.citynav.run_manifest import inputs_section

    manifest = _rows.read_manifest(root)
    perception = manifest.get("perception") or {}
    stamped = perception.get("bake_sha256")
    run_inputs = manifest.get("inputs") or {}
    local = _local_bake_dir(perception.get("tiles_dir_resolved")) or paths.tiles_dir()
    unstamped = [label for key, label in _INPUT_KEYS if not run_inputs.get(key)]
    if not stamped or unstamped:
        missing = (["bake_sha256"] if not stamped else []) + unstamped
        return f"bake: UNVERIFIED (the run stamps no {', '.join(missing)})"
    here = paths.bake_sha256(local)
    if here is None:
        return f"bake: UNKNOWN (no bake at {local})  run={stamped[:12]}"
    if here != stamped:
        return (
            f"bake: *** MISMATCH *** run={stamped[:12]} local={here[:12]} at {local}. "
            f"The SR below was measured against a DIFFERENT bake of the same name; "
            f"it is not comparable to a number measured against this one."
        )
    ours = inputs_section(str(manifest.get("split") or ""))
    absent = [label for key, label in _INPUT_KEYS if not ours.get(key)]
    if absent:
        return (f"bake: UNKNOWN (bake {stamped[:12]} matches; no local "
                f"{', '.join(absent)} to check under {ours['split_file']}, "
                f"{ours['answer_key']}, {ours['ortho_rasters_dir']})")
    differ = [label for key, label in _INPUT_KEYS if ours[key] != run_inputs[key]]
    if differ:
        return (
            f"bake: *** MISMATCH *** bake {stamped[:12]} matches, but the "
            f"{', '.join(differ)} here differ from the run's. The SR below was scored "
            f"against other inputs; it is not comparable to a number scored against these."
        )
    return (f"bake: verified {stamped[:12]} ({local}); split, answer key and "
            f"{len(ours['ortho_rasters'])} ortho rasters match")


def commit_paths(episodes: dict) -> dict[str, int]:
    """Which tier made each commit, as a histogram beside SR.

    The paper's claim is about the Judge, so the share of commits the Judge
    made ITSELF is a headline number, not a footnote: ``judge`` is the Judge's
    own answer, every other label is a deterministic tier's own ``fallback``
    string, and ``none`` is an episode that committed nothing. A run whose
    commits are mostly fallbacks measured the ladder, not the Judge.
    """
    hist: Counter = Counter(str(a.row.get("commit_path") or "unrecorded") for a in episodes.values())
    return dict(hist.most_common())


def sr_pred(episodes: dict) -> tuple[int, int]:
    """SR with the budget taken out: was the COMMIT right, reachable or not,
    as ``(correct, episodes carrying sr_pred)``.

    Its own key, never ``SR``. An agent that names the right object it cannot
    fly to in budget scores 1 here and 0 there, and the gap between the two
    lines is what the budget costs.
    """
    vals = [int(a.row["sr_pred"]) for a in episodes.values()
            if isinstance(a.row.get("sr_pred"), (int, float))]
    return sum(vals), len(vals)


@dataclass(frozen=True)
class Cost:
    """What an arm's scored episodes spent, in the statistics the paper reports.

    Table III and the full-split cost sentence read these fields and nothing
    else, each over EVERY scored episode: per-episode MEAN input and generated
    tokens, the MEDIAN requests (and tokens), and worker hours as the SUM of
    the episodes' wall clocks. Worker hours are worker time, not elapsed: a run
    flies many episodes at once, so no single clock reads that figure.

    ``llm_usage`` is the transport's per-episode sum of every response's
    ``usage``, and ``metrics.compile_s`` the episode's wall clock. The runner
    lands both on every row it scores, aborts and crashes included; an episode
    that sent no request carries the zero record and spends zero. A scored row
    without either was not written by this runner, and the read refuses it
    rather than average over fewer episodes than it scores.
    """

    scored: int
    prompt_total: int
    completion_total: int
    requests_total: int
    prompt_mean: float | None
    completion_mean: float | None
    prompt_median: float | None
    completion_median: float | None
    requests_median: float | None
    worker_h: float


def cost(episodes: dict) -> Cost:
    """The cost statistics over every scored episode (``rows.load_scored``)."""
    landed = list(episodes.values())
    unrecorded = [a.episode_id for a in landed if not isinstance(a.row.get("llm_usage"), dict)]
    unclocked = [a.episode_id for a in landed
                 if not isinstance(a.metrics.get("compile_s"), (int, float))]
    for ids, what in ((unrecorded, "an llm_usage record"), (unclocked, "a metrics.compile_s wall clock")):
        if ids:
            raise SystemExit(
                f"cost: {len(ids)} of {len(landed)} scored episodes carry no {what} "
                f"(first: {sorted(ids)[0]}); the runner lands one on every row it scores, "
                "so these rows were not written by it, and a cost over fewer episodes "
                "than the run scores is not the run's cost"
            )
    usage = [a.row["llm_usage"] for a in landed]
    prompt = [int(u.get("prompt_tokens") or 0) for u in usage]
    completion = [int(u.get("completion_tokens") or 0) for u in usage]
    requests = [int(u.get("requests") or 0) for u in usage]

    def _mean(xs: list[int]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    def _median(xs: list[int]) -> float | None:
        return float(statistics.median(xs)) if xs else None

    return Cost(
        scored=len(landed),
        prompt_total=sum(prompt),
        completion_total=sum(completion),
        requests_total=sum(requests),
        prompt_mean=_mean(prompt),
        completion_mean=_mean(completion),
        prompt_median=_median(prompt),
        completion_median=_median(completion),
        requests_median=_median(requests),
        worker_h=sum(float(a.metrics["compile_s"]) for a in landed) / 3600.0,
    )


def cost_lines(c: dict) -> list[str]:
    """The cost block (``Cost`` as a dict): the per-episode statistics over
    every scored episode, and the totals."""
    return [
        f"cost per episode (over all {c['scored']} scored): "
        f"mean input={c['prompt_mean'] / 1000:,.1f}k "
        f"generated={c['completion_mean'] / 1000:,.1f}k  "
        f"median input={c['prompt_median']:,.0f} generated={c['completion_median']:,.0f} "
        f"requests={c['requests_median']:g}",
        f"cost totals: worker h={c['worker_h']:,.0f}  input={c['prompt_total']:,}  "
        f"generated={c['completion_total']:,}  requests={c['requests_total']:,}",
    ]


def phase_medians(episodes: dict) -> dict | None:
    """Where the wall goes, per stop phase: the runner sums each episode's
    render / segment / project / fold / examine seconds into ``metrics.phase_s``;
    this is each phase's median over the scored episodes that carry one."""
    phases = [a.metrics["phase_s"] for a in episodes.values()
              if isinstance(a.metrics.get("phase_s"), dict)]
    if not phases:
        return None
    return {
        "n": len(phases),
        "median_s": {k: statistics.median(float(ph.get(k) or 0.0) for ph in phases)
                     for k in phases[0]},
    }


def outcome_counts(episodes: dict) -> dict[str, int]:
    """The scored episodes that ended without a flown commit, by how.

    ``crashed``: the runner's attempt raised outside the infrastructure and
    landed as a scored failure (``status: crashed``). ``aborted``: no commit
    and no flight, the pre-takeoff abort (``commit_path: none`` and zero
    steps). ``no_commit``: every non-crashed episode that committed nothing,
    aborted or flown (``rows.commits_nothing``); the K sweep's no-commitment
    count.
    """
    out = {"crashed": 0, "aborted": 0, "no_commit": 0}
    for a in episodes.values():
        if _rows.is_crashed(a.row):
            out["crashed"] += 1
            continue
        if _rows.commits_nothing(a.row):
            out["no_commit"] += 1
            if not a.metrics.get("steps_taken"):
                out["aborted"] += 1
    return out


def spl(scored: dict[str, dict]) -> tuple[float, int]:
    """``(mean SPL over every scored episode, successes carrying no spl_pos)``.

    SPL is ``SR * L_opt / max(L_opt, L_agent)``, so an unsuccessful episode
    contributes 0 whatever its row carries, and the mean is over all scored
    episodes, Table I's denominator. A success without ``spl_pos`` (a flight
    of fewer than two poses) contributes 0 and is counted.
    """
    total = 0.0
    missing = 0
    for m in scored.values():
        if not m.get("SR"):
            continue
        if isinstance(m.get("spl_pos"), (int, float)):
            total += float(m["spl_pos"])
        else:
            missing += 1
    return (total / len(scored) if scored else float("nan")), missing


def llm_failures(episodes: dict) -> dict[str, int]:
    """Model requests that timed out or were cancelled, summed over every
    scored episode's ``llm_usage`` (keys ``timed_out`` and ``cancelled``)."""
    usage = [a.row.get("llm_usage") or {} for a in episodes.values()]
    return {k: sum(int(u.get(k) or 0) for u in usage) for k in ("timed_out", "cancelled")}


#: What the transport, the segmenter and the stop round's deadline cost an
#: episode without failing it, as its row counts it: ``(label, where, key)``.
#: Each but the last lost the method something it never read.
_TRANSPORT_COUNTERS = (
    ("reasoners lost to transport", "metrics", "reasoners_lost_to_transport"),
    ("stop rounds lost to transport", "metrics", "stop_rounds_lost_to_transport"),
    ("late stop results", "metrics", "late_stop_results"),
    ("SAHI tiles failed", "metrics", "sam_tiles_failed"),
    ("calls the serve outlasted", "llm_usage", "transport_failures"),
    # Ridden out: an attempt the transport retried and a later one answered.
    ("attempts retried", "llm_usage", "transport_retries"),
)
_RIDDEN_OUT = frozenset({"transport_retries"})


def _counter(a, where: str, key: str) -> int:
    section = a.metrics if where == "metrics" else (a.row.get(where) or {})
    value = section.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def transport_costs(episodes: dict) -> dict:
    """Each counter's total and the episodes it touched, over the scored
    episodes, and SR over two subsets: the episodes nothing was lost in
    (every counter but the retries zero) and the ones no transport fault
    touched at all. A row that predates a counter counts it zero."""
    counts = {key: {"total": 0, "episodes": 0} for _, _, key in _TRANSPORT_COUNTERS}
    nothing_lost = {"n": 0, "SR": 0}
    untouched = {"n": 0, "SR": 0}
    for a in episodes.values():
        values = {key: _counter(a, where, key) for _, where, key in _TRANSPORT_COUNTERS}
        for key, value in values.items():
            counts[key]["total"] += value
            counts[key]["episodes"] += bool(value)
        success = bool(a.metrics.get("SR"))
        if not any(v for k, v in values.items() if k not in _RIDDEN_OUT):
            nothing_lost["n"] += 1
            nothing_lost["SR"] += success
            if not any(values.values()):
                untouched["n"] += 1
                untouched["SR"] += success
    return {"counters": counts, "nothing_lost": nothing_lost, "untouched": untouched}


def transport_cost_lines(costs: dict) -> list[str]:
    """The counters' line, then SR over the two subsets
    (:func:`transport_costs`)."""
    labels = {key: label for label, _, key in _TRANSPORT_COUNTERS}
    counters = costs["counters"]
    lost, untouched = costs["nothing_lost"], costs["untouched"]
    return [
        "transport and deadline costs (total, episodes): " + "  ".join(
            f"{labels[k]}={v['total']:,} ({v['episodes']:,})" for k, v in counters.items()
        ),
        f"SR over the {lost['n']} episodes nothing was lost in = {pct(lost['SR'], lost['n'])}",
        f"SR over the {untouched['n']} episodes no transport fault touched = "
        f"{pct(untouched['SR'], untouched['n'])}",
    ]


def _fid_provenance(fid) -> str:
    """``detected`` for a node perception added (the runtime graph mints every
    detection ``detected_<n>``), ``prior`` for any other committed fid, ``none``
    for an episode that committed nothing."""
    if not fid:
        return "none"
    return "detected" if str(fid).startswith("detected_") else "prior"


#: The selected-node strata, in print order.
_STRATA = ("detected", "prior", "none")


def provenance(episodes: dict) -> dict[str, dict[str, int]]:
    """SR by the provenance of the node the episode selected.

    Per stratum over the scored episodes: how many selected such a node and
    how many of those succeeded. The strata describe the selected node's
    origin and positional success; a detected node can coincide with an object
    the prior also holds.
    """
    out = {k: {"selected": 0, "SR": 0} for k in _STRATA}
    for a in episodes.values():
        stratum = out[_fid_provenance(a.row.get("commit_fid"))]
        stratum["selected"] += 1
        stratum["SR"] += bool(a.metrics.get("SR"))
    return {k: v for k, v in out.items() if v["selected"]}


def provenance_lines(prov: dict[str, dict[str, int]]) -> list[str]:
    """One line per stratum: its SR, and its share of ALL the run's successes."""
    all_wins = sum(v["SR"] for v in prov.values())
    return [
        f"provenance {k}: selected {v['selected']}  SR = {pct(v['SR'], v['selected'])}  "
        f"share of successes = {pct(v['SR'], all_wins)}"
        for k, v in prov.items()
    ]


#: The referent buckets, in print order (``benchmarks.citynav.scoring.classify_referent``).
_BUCKETS = ("car", "building", "other", "?")


def report(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """This run's headline numbers. ``only`` restricts every figure to those
    episodes; the restriction lands on the pick (``rows.load_scored``), before
    a single number is derived, so every figure covers one set."""
    read = _rows.load_scored(root, only, allow_partial=allow_partial)
    episodes, stats = read.episodes, read.stats
    scored = read.metrics
    n = len(scored)
    if n == 0:
        raise SystemExit(
            f"run_report: no scored rows under {root} "
            f"(attempt rows: {stats.rows}, no_metrics: {stats.no_metrics}, "
            f"infra: {stats.infra})"
        )
    mean_spl, spl_missing = spl(scored)
    joint = Counter((bool(m.get("OSR")), bool(m.get("SR"))) for m in scored.values())
    buckets: dict[str, dict[str, int]] = {}
    for m in scored.values():
        b = buckets.setdefault(m.get("referent_bucket") or "?", {"n": 0, "SR": 0})
        b["n"] += 1
        b["SR"] += bool(m.get("SR"))
    return {
        "root": str(root),
        "bake": bake_line(root),
        "scored": n,
        "selected": read.selected,
        "shortfall": read.shortfall,
        "restricted": read.only is not None,
        # ATTEMPTS (ledger rows), superseded ones included.
        "attempts": stats.rows,
        "replicates_discarded": read.replicates,
        "no_metrics": stats.no_metrics,
        "crashed_attempts": stats.crashed,
        "infra_attempts": stats.infra,
        "infra_episodes": len(stats.infra_episodes),
        "infra_errors": stats.infra_histogram(),
        "criterion": run_criterion(list(scored.values())),
        "ring_m": read.ring_m,
        "SR": sum(1 for m in scored.values() if m.get("SR")),
        "OSR": sum(1 for m in scored.values() if m.get("OSR")),
        "SPL": round(mean_spl, 3),
        "spl_missing": spl_missing,
        **outcome_counts(episodes),
        # SR given entry. OSR=0,SR=1 is impossible by construction (SR is the
        # final pose inside R, OSR any pose inside R), so a nonzero count there
        # means the two metrics came from different geometry.
        "entered_finished": joint[(True, True)],
        "entered_left": joint[(True, False)],
        "never_entered": joint[(False, False)],
        "sr_without_osr": joint[(False, True)],
        "sr_pred": list(sr_pred(episodes)),
        "commit_path": commit_paths(episodes),
        "provenance": provenance(episodes),
        "cost": dataclasses.asdict(cost(episodes)),
        "phase_s": phase_medians(episodes),
        "llm_requests": llm_failures(episodes),
        "transport_costs": transport_costs(episodes),
        "by_bucket": {k: buckets[k] for k in _BUCKETS if k in buckets},
    }


def render(r: dict) -> None:
    n = r["scored"]
    print(f"\n=== {r['root']} ===")
    print(r["bake"])
    selected = r["selected"] if r["selected"] is not None else "?"
    print(
        f"scored={n}  selected={selected}  "
        f"attempts={r['attempts']}  replicates_discarded={r['replicates_discarded']}  "
        f"no_metrics={r['no_metrics']}  crashed_attempts={r['crashed_attempts']}  "
        f"infra_attempts={r['infra_attempts']}"
    )
    if r["infra_attempts"]:
        print(f"infra: {r['infra_attempts']} attempts over {r['infra_episodes']} episodes "
              f"({_rows.histogram_text(r['infra_errors'])})")
    if r["restricted"]:
        print(f"restricted: {n} scored of the {selected} episodes restricted to")
    if r["shortfall"]:
        print(f"*** PARTIAL (--allow-partial): {r['shortfall']} ***")
    print(f"criterion: {criterion_label(r['criterion'], r['ring_m'])}")
    print(f"SR = {pct(r['SR'], n)}")
    print(f"OSR = {pct(r['OSR'], n)}")
    print(f"SPL = {r['SPL']:.3f} (mean over {n}; an unsuccessful episode scores 0"
          + (f"; {r['spl_missing']} successes carry no spl_pos and score 0)"
             if r["spl_missing"] else ")"))
    print(f"aborted before takeoff (no commit, never flew; scored as failures) = {r['aborted']}")
    print(f"crashed (scored as failures) = {r['crashed']}")
    print(f"no commitment = {r['no_commit']} "
          f"(aborted {r['aborted']}, flew without a commit {r['no_commit'] - r['aborted']})")
    print(
        f"OSRxSR: entered+finished={r['entered_finished']}  "
        f"entered+left={r['entered_left']}  never_entered={r['never_entered']}  "
        f"impossible(SR w/o OSR)={r['sr_without_osr']}  "
        f"conversion(SR|OSR)={pct(r['entered_finished'], r['OSR'])}"
    )
    correct, carrying = r["sr_pred"]
    print(f"sr_pred (commit correct, budget aside) = {pct(correct, carrying)}" if carrying
          else "sr_pred = -- (no row carries sr_pred)")
    print("commit_path: " + "  ".join(f"{k}={pct(v, n)}" for k, v in r["commit_path"].items()))
    for line in provenance_lines(r["provenance"]):
        print(line)
    for line in cost_lines(r["cost"]):
        print(line)
    if r["phase_s"]:
        print("phase s median " + " ".join(f"{k}={v:.0f}" for k, v in r["phase_s"]["median_s"].items())
              + f" (n={r['phase_s']['n']})")
    print(f"llm requests: timed out={r['llm_requests']['timed_out']:,}  "
          f"cancelled={r['llm_requests']['cancelled']:,}")
    for line in transport_cost_lines(r["transport_costs"]):
        print(line)
    print("by bucket: " + "   ".join(f"{k}: {pct(v['SR'], v['n'])}" for k, v in r["by_bucket"].items()))


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path, help="run roots, each reported in turn")
    _rows.add_episodes_of(ap)
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    only = _rows.episodes_of(args.episodes_of, allow_partial=args.allow_partial)
    reports = [report(root, only, allow_partial=args.allow_partial) for root in args.roots]
    if args.json:
        _rows.print_json(reports)
        return 0
    for r in reports:
        if only is not None:
            print(f"\n{_rows.restriction_line(only, args.episodes_of)}")
        render(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
