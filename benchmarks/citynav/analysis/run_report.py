"""The headline report for one run root: Table I's SR, OSR and SPL, and what sits behind them.

The per-episode record is the ledger row (``episodes.jsonl``, read through
``analysis.rows``); its ``metrics`` dict carries the runner's own ``SR`` and
``OSR``, which are never recomputed from poses. Which attempt represents an
episode is ``analysis.rows``'s rule: the first fully complete attempt by start
time.

Beside the headline it prints, each on its own line: the episodes that
aborted before takeoff (no commit, never flew) and the episodes that crashed,
both scored as failures; SR given entry (``conversion(SR|OSR)``); the
commit-tier histogram; SR by selected-node provenance; and the cost block
(``Cost``).

``--episodes-of <root>`` reports one run over another run's scored episodes,
so the full run reads on the 1,000 episodes an arm drew, and every figure is
over that one set.

Usage:
    python -m benchmarks.citynav.analysis.run_report <root> [<root> ...]
    python -m benchmarks.citynav.analysis.run_report <full root> --episodes-of <arm root>
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from benchmarks.citynav.analysis import rows as _rows


def load_run(root: Path) -> tuple[dict[str, dict], int]:
    """``(episode_id -> its scored metrics, ledger rows carrying no metrics)``.

    The pick is ``rows.pick_attempts``. An episode whose pick carries no
    metrics is absent from the first map; the second count is of ROWS, not
    episodes, since one episode can leave both an unscored and a scored row.
    """
    picked, stats = _rows.load_attempts(root)
    scored = {eid: a.metrics for eid, a in picked.items() if a.metrics}
    return scored, stats.no_metrics


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else f"{num}/0 (--)"


#: How each criterion prints.
_CRITERION_LABEL = {"ring": "the 20 m ring on the drone's final replay pose"}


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
            "written by benchmarks.citynav.run_benchmark.record"
        )
    if len(seen) > 1:
        raise SystemExit(
            f"run mixes success criteria {sorted(seen)}: these rows were not "
            "all scored on the same mask, so no single SR speaks for them. "
            "Split the run tree by criterion and report each."
        )
    return seen.pop()


_REPO_ROOT = Path(__file__).resolve().parents[3]


def read_manifest(root: Path) -> dict:
    """The run's receipt, ``<root>/run_manifest.json``; ``{}`` when the root
    carries none."""
    try:
        return json.loads((root / "run_manifest.json").read_text())
    except (OSError, ValueError):
        return {}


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

    manifest = read_manifest(root)
    perception = manifest.get("perception") or {}
    stamped = perception.get("bake_sha256")
    run_inputs = manifest.get("inputs") or {}
    local = _local_bake_dir(perception.get("tiles_dir_resolved")) or paths.TILES_DIR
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


def commit_path_line(picked: dict) -> str:
    """Which tier made each commit, as a histogram beside SR.

    The paper's claim is about the Judge, so the share of commits the Judge
    made ITSELF is a headline number, not a footnote: ``judge`` is the Judge's
    own answer, every other label is a deterministic tier's own ``fallback``
    string, and ``none`` is an episode that committed nothing. A run whose
    commits are mostly fallbacks measured the ladder, not the Judge.
    """
    hist: Counter = Counter(
        str(a.row.get("commit_path") or "unrecorded")
        for a in picked.values()
        if a.metrics
    )
    total = sum(hist.values()) or 1
    return "commit_path: " + "  ".join(
        f"{k}={v}({100 * v / total:.0f}%)" for k, v in hist.most_common()
    )


def sr_pred_line(picked: dict) -> str:
    """SR with the budget taken out: was the COMMIT right, reachable or not.

    Its own key, never ``SR``. An agent that names the right object it cannot
    fly to in budget scores 1 here and 0 there, and the gap between the two
    lines is what the budget costs.
    """
    vals = [
        a.row.get("sr_pred") for a in picked.values()
        if a.metrics and isinstance(a.row.get("sr_pred"), (int, float))
    ]
    if not vals:
        return "sr_pred = -- (no row carries sr_pred)"
    return f"sr_pred (commit correct, budget aside) = {_pct(sum(vals), len(vals))}"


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


def cost(picked: dict) -> Cost:
    """The cost statistics over every scored pick (``rows.load_attempts``)."""
    landed = [a for a in picked.values() if a.metrics]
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


def cost_lines(c: Cost) -> list[str]:
    """The cost block: the per-episode statistics over every scored episode,
    and the totals."""
    lines = []
    if c.scored:
        lines.append(
            f"cost per episode (over all {c.scored} scored): "
            f"mean input={c.prompt_mean / 1000:,.1f}k "
            f"generated={c.completion_mean / 1000:,.1f}k  "
            f"median input={c.prompt_median:,.0f} generated={c.completion_median:,.0f} "
            f"requests={c.requests_median:g}"
        )
    lines.append(
        f"cost totals: worker h={c.worker_h:,.0f}  input={c.prompt_total:,}  "
        f"generated={c.completion_total:,}  requests={c.requests_total:,}"
    )
    return lines


def phase_line(picked: dict) -> str | None:
    """Where the wall goes, per stop phase: the runner sums each episode's
    render / segment / project / fold / examine seconds into ``metrics.phase_s``;
    the line prints each phase's median over the scored episodes."""
    phases = [a.metrics["phase_s"] for a in picked.values()
              if a.metrics and isinstance(a.metrics.get("phase_s"), dict)]
    if not phases:
        return None
    return "phase s median " + " ".join(
        f"{k}={statistics.median(float(ph.get(k) or 0.0) for ph in phases):.0f}"
        for k in phases[0]
    ) + f" (n={len(phases)})"


def outcome_counts(picked: dict) -> dict[str, int]:
    """The scored episodes that ended without a flown commit, by how.

    ``crashed``: the runner's attempt raised outside the infrastructure and
    landed as a scored failure (``status: crashed``). ``aborted``: no commit
    and no flight, the pre-takeoff abort (``commit_path: none`` and zero
    steps). ``no_commit``: every non-crashed episode that committed nothing,
    aborted or flown; the K sweep's no-commitment count.
    """
    out = {"crashed": 0, "aborted": 0, "no_commit": 0}
    for a in picked.values():
        if not a.metrics:
            continue
        if _rows.is_crashed(a.row):
            out["crashed"] += 1
            continue
        if (a.row.get("commit_path") or "none") == "none":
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


def llm_failure_line(picked: dict) -> str:
    """Model requests that timed out or were cancelled, summed over every
    scored episode's ``llm_usage`` (keys ``timed_out`` and ``cancelled``)."""
    usage = [a.row["llm_usage"] for a in picked.values() if a.metrics]
    timed_out = sum(int(u.get("timed_out") or 0) for u in usage)
    cancelled = sum(int(u.get("cancelled") or 0) for u in usage)
    return f"llm requests: timed out={timed_out:,}  cancelled={cancelled:,}"


def report(root: Path, only: set[str] | None = None) -> dict[str, dict]:
    """This run's headline. ``only`` restricts every figure to those episodes.

    The restriction lands on the pick, before a single number is derived, so
    every line below covers one set.
    """
    picked, stats = _rows.load_attempts(root)
    # Counted before the restriction: the read line describes the ROOT's read,
    # and a restriction discards no replicate.
    replicates = stats.keyed - len(picked)
    if only is not None:
        picked = {eid: a for eid, a in picked.items() if eid in only}
    scored = {eid: a.metrics for eid, a in picked.items() if a.metrics}
    n = len(scored)
    if n == 0:
        raise SystemExit(
            f"run_report: no scored rows under {root} "
            f"(tier: {stats.tier}, files: {stats.files}, "
            f"attempt rows: {stats.rows}, no_metrics: {stats.no_metrics}, "
            f"infra: {stats.infra})"
        )
    criterion = run_criterion(list(scored.values()))
    selected = (read_manifest(root).get("selection") or {}).get("episodes_n")
    print(f"\n=== {root} ===")
    print(bake_line(root))
    # ``scored`` and ``selected`` count EPISODES; every other field counts
    # ATTEMPTS (ledger rows), superseded ones included.
    print(
        f"scored={n}  selected={selected if selected is not None else '?'}  "
        f"attempts={stats.rows}  replicates_discarded={replicates}  "
        f"no_metrics={stats.no_metrics}  crashed_attempts={stats.crashed}  "
        f"infra_attempts={stats.infra}"
    )
    if only is not None:
        print(f"restricted: {n} scored of the {len(only)} episodes restricted to")
    print(f"criterion: {_CRITERION_LABEL.get(criterion, criterion)}")

    sr = sum(1 for m in scored.values() if m.get("SR"))
    osr = sum(1 for m in scored.values() if m.get("OSR"))
    mean_spl, spl_missing = spl(scored)
    print(f"SR = {_pct(sr, n)}")
    print(f"OSR = {_pct(osr, n)}")
    print(f"SPL = {mean_spl:.3f} (mean over {n}; an unsuccessful episode scores 0"
          + (f"; {spl_missing} successes carry no spl_pos and score 0)" if spl_missing else ")"))
    outcomes = outcome_counts(picked)
    print(f"aborted before takeoff (no commit, never flew; scored as failures) = {outcomes['aborted']}")
    print(f"crashed (scored as failures) = {outcomes['crashed']}")
    print(f"no commitment = {outcomes['no_commit']} "
          f"(aborted {outcomes['aborted']}, flew without a commit "
          f"{outcomes['no_commit'] - outcomes['aborted']})")
    # SR given entry. OSR=0,SR=1 is impossible by construction (SR is the
    # final pose inside R, OSR any pose inside R), so a nonzero count there
    # means the two metrics came from different geometry.
    joint = Counter((bool(m.get("OSR")), bool(m.get("SR"))) for m in scored.values())
    print(
        f"OSRxSR: entered+finished={joint[(True, True)]}  "
        f"entered+left={joint[(True, False)]}  never_entered={joint[(False, False)]}  "
        f"impossible(SR w/o OSR)={joint[(False, True)]}  "
        f"conversion(SR|OSR)={_pct(joint[(True, True)], osr)}"
    )
    print(sr_pred_line(picked))
    print(commit_path_line(picked))
    for line in provenance_lines(picked):
        print(line)
    for line in cost_lines(cost(picked)):
        print(line)
    phases = phase_line(picked)
    if phases:
        print(phases)
    print(llm_failure_line(picked))

    # SR by referent bucket (a text proxy for the target's class).
    bt: Counter = Counter()
    bs: Counter = Counter()
    for m in scored.values():
        b = m.get("referent_bucket") or "?"
        bt[b] += 1
        bs[b] += bool(m.get("SR"))
    print("by bucket: " + "   ".join(_label(k, bs[k], bt[k]) for k in _BUCKETS if bt[k]))
    return scored


_BUCKETS = ("car", "building", "other", "?")


def _fid_provenance(fid) -> str:
    """``detected`` for a node perception added (the runtime graph mints every
    detection ``detected_<n>``), ``prior`` for any other committed fid, ``none``
    for an episode that committed nothing."""
    if not fid:
        return "none"
    return "detected" if str(fid).startswith("detected_") else "prior"


def provenance_lines(picked: dict) -> list[str]:
    """SR by the provenance of the node the episode selected.

    One line per stratum over the scored episodes: how many selected such a
    node, how many of those succeeded and at what rate, and that stratum's
    share of ALL the run's successes. The strata describe the selected node's
    origin and positional success; a detected node can coincide with an object
    the prior also holds.
    """
    total: Counter = Counter()
    wins: Counter = Counter()
    for a in picked.values():
        if not a.metrics:
            continue
        stratum = _fid_provenance(a.row.get("commit_fid"))
        total[stratum] += 1
        wins[stratum] += bool(a.metrics.get("SR"))
    all_wins = sum(wins.values())
    return [
        f"provenance {k}: selected {total[k]}  SR = {_pct(wins[k], total[k])}  "
        f"share of successes = {_pct(wins[k], all_wins)}"
        for k in ("detected", "prior", "none")
        if total[k]
    ]


def _label(name: str, suc: int, tot: int) -> str:
    return f"{name}:{suc}/{tot}({100 * suc / tot:.0f}%)" if tot else f"{name}:0"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("roots", nargs="+", type=Path, help="run roots, each reported in turn")
    ap.add_argument("--episodes-of", type=Path, default=None,
                    help="restrict every root to the episodes this run root scores")
    args = ap.parse_args(argv)
    only = _rows.scored_episode_ids(args.episodes_of) if args.episodes_of else None
    if args.episodes_of and not only:
        raise SystemExit(f"--episodes-of {args.episodes_of}: scores no episode; refusing")
    for root in args.roots:
        if only is not None:
            print(f"\nover the {len(only)} episodes {args.episodes_of} scores")
        report(root, only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
