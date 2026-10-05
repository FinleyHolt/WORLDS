"""Canonical single-run / paired SR report for a run root.

ONE trustworthy view so analysis stops hand-rolling reads against the
wrong nesting. The authoritative per-episode record is the ledger row's
``metrics`` dict (``episodes.jsonl``, read through ``analysis.rows``); the
commit-provenance fields live at ``metrics.committed_fid``. The success
bit is ``metrics.SR`` (the runner's authoritative score) -- do NOT
recompute SR from ``pred_xy`` vs ``target_xy``.

WHICH attempt represents an episode is decided in ``analysis.rows``: the
FIRST fully complete attempt, ordered by attempt START time. Every reader
in the tree shares that one rule. Read its module docstring before
touching selection here.

Rows with NO ``metrics`` are worker crashes and no-commit misses. They
carry an episode_id but no result, so they are COUNTED and reported
explicitly as ``no_metrics`` rather than silently dropped -- the
denominator is never quietly inflated, and never quietly deflated either.

``--episodes-of <root>`` reports one run over ANOTHER run's episodes, so a
control that flew a whole split reads on the episodes an ablation drew. The
restricting set is that root's own scored episodes (``rows.scored_episode_ids``),
which makes the restricted denominator the ablation's denominator.

Usage:
    python -m benchmarks.citynav.analysis.run_report output/<run>
    python -m benchmarks.citynav.analysis.run_report output/<run_a> output/<run_b>  # paired
    python -m benchmarks.citynav.analysis.run_report <full root> --episodes-of <arm root>
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from benchmarks.citynav.analysis import rows as _rows


def load_run(root: Path) -> tuple[dict[str, dict], int]:
    """Return (episode_id -> that episode's scored metrics, no_metrics rows).

    Selection is the shared rule (``rows.pick_attempts``): each episode's
    result is its FIRST FULLY COMPLETE attempt, ordered by attempt START
    time -- NOT the last row in the file. The ledger appends on
    COMPLETION, so last-row-wins scored whichever replicate happened to
    finish last, which under the pre-f22e8fd dispatch was a coin flip.

    ``no_metrics`` is a ROW count: ledger rows carrying no metrics dict at
    all. It is NOT a count of unscored episodes -- one episode can
    contribute both a crash row and a scored row.

    Episodes whose pick carries no metrics (an episode that never
    committed) are absent from ``scored``, so the return contract is
    unchanged and ``report`` / ``paired`` need no adaptation.
    """
    picked, stats = _rows.load_attempts(root)
    scored = {eid: a.metrics for eid, a in picked.items() if a.metrics}
    return scored, stats.no_metrics


def _pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else f"{num}/0 (--)"


#: How each criterion prints. ``None`` is a run flown before the rows carried
#: the stamp -- named as unrecorded rather than guessed at.
_CRITERION_LABEL = {
    "ring": "the 20 m ring on the drone's final replay pose",
    None: "UNRECORDED (a run flown before the stamp)",
}


def run_criterion(metrics: list[dict]) -> str | None:
    """The criterion these rows were scored under, or ``None`` if unstamped.

    Read off the rows, never inferred from coverage. A run whose rows
    disagree is a merged artifact and says so loudly rather than picking the
    majority: two criteria in one report is exactly the confusion this key
    exists to end.
    """
    seen = {m.get("success_criterion") for m in metrics}
    seen.discard(None)
    if len(seen) > 1:
        raise SystemExit(
            f"run mixes success criteria {sorted(seen)} -- these rows were "
            "not all scored on the same mask, so no single SR speaks for "
            "them. Split the run tree by criterion and report each."
        )
    return seen.pop() if seen else None


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _manifest(root: Path) -> dict:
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


def bake_line(root: Path) -> str:
    """One line saying whether this run's tile bake is the one on disk now.

    Every other provenance check compares NAMES. Two bakes of the same
    blocks live at the same path under the same name and pass all of them,
    and the SR moves anyway (0.351 vs 0.169 on identical episodes). This
    compares content.

    WHICH bake to compare against is the run's own business, in this order:
    the suffix it declared, else the tiles dir it recorded resolving. Only
    a run that recorded neither falls back to this checkout's default bake
    -- reaching for that default first is how a run over another map
    reported a mismatch against CityNav tiles on every read.

    Never raises and never refuses: a run flown before the stamp existed
    has no hash to check, and saying so is the honest state. Missing tiles
    are reported as unknown, not as a pass.
    """
    from benchmarks.citynav import paths

    perception = _manifest(root).get("perception") or {}
    stamped = perception.get("bake_sha256")
    suffix = perception.get("expect_tiles_suffix")
    local = (
        (_REPO_ROOT / suffix)
        if suffix
        else _local_bake_dir(perception.get("tiles_dir_resolved")) or paths.TILES_DIR
    )

    if not stamped:
        return f"bake: UNVERIFIED (run stamps no bake_sha256)  expect={suffix or '?'}"
    here = paths.bake_sha256(local)
    if here is None:
        return f"bake: UNKNOWN (no bake at {local})  run={stamped[:12]}"
    if here == stamped:
        return f"bake: verified {stamped[:12]} ({suffix or local})"
    return (
        f"bake: *** MISMATCH *** run={stamped[:12]} local={here[:12]} at {local}. "
        f"The SR below was measured against a DIFFERENT bake of the same name; "
        f"it is not comparable to a number measured against this one."
    )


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
    else: per-episode MEAN input and generated tokens over the episodes that
    carry a token record, the MEDIAN requests (and tokens) over the same
    episodes, and worker hours as the SUM of every scored episode's wall
    clock. Worker hours are worker time, not elapsed: a run flies many
    episodes at once, so no single clock reads that figure.

    ``llm_usage`` is the transport's per-episode sum of every response's
    ``usage``. An episode whose row carries none is outside the token
    statistics and counted by ``scored - usage_n``, never read as zero.
    """

    scored: int
    usage_n: int
    prompt_total: int
    completion_total: int
    requests_total: int
    prompt_mean: float | None
    completion_mean: float | None
    prompt_median: float | None
    completion_median: float | None
    requests_median: float | None
    worker_h: float
    wall_n: int


def cost(picked: dict) -> Cost:
    """The cost statistics over the scored picks (``rows.load_attempts``)."""
    landed = [a for a in picked.values() if a.metrics]
    usage = [a.row["llm_usage"] for a in landed if isinstance(a.row.get("llm_usage"), dict)]
    walls = [float(a.metrics["compile_s"]) for a in landed
             if isinstance(a.metrics.get("compile_s"), (int, float))]
    prompt = [int(u.get("prompt_tokens") or 0) for u in usage]
    completion = [int(u.get("completion_tokens") or 0) for u in usage]
    requests = [int(u.get("requests") or 0) for u in usage]

    def _mean(xs: list[int]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    def _median(xs: list[int]) -> float | None:
        return float(statistics.median(xs)) if xs else None

    return Cost(
        scored=len(landed),
        usage_n=len(usage),
        prompt_total=sum(prompt),
        completion_total=sum(completion),
        requests_total=sum(requests),
        prompt_mean=_mean(prompt),
        completion_mean=_mean(completion),
        prompt_median=_median(prompt),
        completion_median=_median(completion),
        requests_median=_median(requests),
        worker_h=sum(walls) / 3600.0,
        wall_n=len(walls),
    )


def cost_lines(c: Cost) -> list[str]:
    """The cost block: who carries a token record, the per-episode statistics,
    and the totals."""
    lines = [f"cost: token record on {c.usage_n} of {c.scored} scored episodes; "
             f"wall clock on {c.wall_n}"]
    if c.usage_n:
        lines.append(
            f"cost per episode: mean input={c.prompt_mean / 1000:,.1f}k "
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


def report(root: Path, only: set[str] | None = None) -> dict[str, dict]:
    """This run's headline. ``only`` restricts every figure to those episodes.

    The restriction lands on the PICK, before a single number is derived, so
    the SR, the commit-path histogram, the aborts and the route terms are all
    one subset rather than a headline over one set and a histogram over
    another.
    """
    picked, stats = _rows.load_attempts(root)
    # Counted before the restriction: every counter on the read line below
    # describes the ROOT's read, and a restriction discards no replicate.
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
    sr = sum(1 for m in scored.values() if m.get("SR"))
    _criterion = run_criterion(list(scored.values()))
    print(f"\n=== {root} ===")
    print(f"source: {stats.tier} tier, {stats.files} file(s)")
    print(bake_line(root))
    # ``rows`` counts ATTEMPTS; ``scored`` counts EPISODES. Their sum was
    # never a total, which is what made the old rows_total misleading.
    print(
        f"scored={n}  attempts={stats.rows}  "
        f"replicates_discarded={replicates}  "
        f"no_metrics(crash/no-commit)={stats.no_metrics}  "
        f"timeouts(wall-clock)={stats.timed_out}  "
        f"infra(re-queued)={stats.infra}"
    )
    if only is not None:
        # The counters above are the ROOT's; the scored count is the subset's.
        print(f"restricted: {n} scored of the {len(only)} episodes restricted to")
    # WHICH CRITERION THIS RUN IS SCORED UNDER, read off the rows' own stamp.
    # There is ONE number now -- ``SR`` is the verdict under the bench's mask,
    # and ``success_criterion`` says which mask that was. The >=90%-of-rows-
    # resolve-a-shape heuristic this replaces existed because nothing on a row
    # said; it had already been copied to two other readers and diverged once.
    print(f"criterion: {_CRITERION_LABEL.get(_criterion, _criterion)}")
    print(f"SR = {_pct(sr, n)}")
    # The one route term on a scored row. Absent on a row that never flew.
    spl = [float(m["spl_pos"]) for m in scored.values()
           if isinstance(m.get("spl_pos"), (int, float))]
    print(f"mean spl_pos = {sum(spl) / len(spl):.4f} (n={len(spl)})" if spl
          else "mean spl_pos = -- (no scored row carries spl_pos)")
    print(sr_pred_line(picked))
    print(commit_path_line(picked))
    for line in cost_lines(cost(picked)):
        print(line)
    phases = phase_line(picked)
    if phases:
        print(phases)
    if _criterion is None:
        # A run flown before the rows carried the stamp. This bench declares
        # one criterion, so the number above IS the ring -- what is missing is
        # the row's own record of it, which is the thing a later reader would
        # have to take on trust.
        print("  ^ this run predates the criterion stamp: the SR above is the "
              "20 m ring, but the rows do not say so themselves.")

    # OSR and the (OSR, SR) joint. SR alone cannot say whether a run got
    # WORSE at reaching the target or better at committing once it did:
    # OSR fell 0.68 -> 0.64 on the default-frame arm while SR rose, and
    # neither marginal shows that. Conversion = SR/OSR is the cell that
    # moved. OSR=0,SR=1 is impossible by construction (SR is the final
    # pose inside R, OSR the trajectory minimum inside R), so a nonzero
    # count there means the two metrics came from different geometry.
    #
    # OSR is RING-basis and rides ring rows only. On a bench scored against
    # the target's own shape the rows carry none, and printing 0/n there
    # would put a total-failure-to-reach on the report of a run that never
    # asked the question. The block is skipped instead of zeroed.
    osr_rows = [m for m in scored.values() if "OSR" in m]
    if osr_rows:
        osr = sum(1 for m in osr_rows if m.get("OSR"))
        joint = Counter((bool(m.get("OSR")), bool(m.get("SR"))) for m in osr_rows)
        print(f"overall OSR = {_pct(osr, len(osr_rows))}")
        print(
            f"OSRxSR: reached+committed={joint[(True, True)]}  "
            f"reached+missed={joint[(True, False)]}  "
            f"never_reached={joint[(False, False)]}  "
            f"impossible(SR w/o OSR)={joint[(False, True)]}  "
            f"conversion(SR|OSR)={_pct(joint[(True, True)], osr)}"
        )

    # SR by referent bucket.
    bt: Counter = Counter()
    bs: Counter = Counter()
    for m in scored.values():
        b = m.get("referent_bucket") or "?"
        bt[b] += 1
        bs[b] += bool(m.get("SR"))
    print("by bucket: " + "   ".join(_label(k, bs[k], bt[k]) for k in _BUCKETS if bt[k]))

    for line in provenance_lines(picked):
        print(line)

    # Among SCORED FAILS: was the committed xy itself within the success
    # radius? A stage fact, not a cause — why the commit landed where it
    # did takes reading the episode.
    fails = [m for m in scored.values() if not m.get("SR")]
    commit_in = sum(1 for m in fails if m.get("commit_would_score") is True)
    commit_out = sum(1 for m in fails if m.get("commit_would_score") is False)
    unk = len(fails) - commit_in - commit_out
    print(
        f"fails={len(fails)}: commit_within_R={commit_in}  "
        f"commit_beyond_R={commit_out}  (no commit_xy={unk})"
    )


    # No failure-mode buckets here, deliberately. The retired _stage split
    # keyed on OSR, which sorts misses by transit proximity while reading
    # as mechanism; measured, the dominant funnel loss was the same on both
    # sides of it. Mechanism takes
    # a person or agent reading the episode's own record.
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


def paired(root_a: Path, root_b: Path) -> None:
    """Paired SR on the shared scored episode set (apples-to-apples).

    UNDER THE SAME CRITERION THE HEADLINE USES -- now by construction
    rather than by two readers deriving it the same way. ``SR`` is the
    verdict under whichever mask ran, so this pairs the same quantity
    ``report`` printed. The criterion is still NAMED in the header so no
    one has to infer which question moved, and a pairing ACROSS criteria
    refuses: it would difference two different questions.
    """
    a, _ = load_run(root_a)
    b, _ = load_run(root_b)
    shared = sorted(set(a) & set(b))
    crit_a = run_criterion([a[e] for e in shared])
    crit_b = run_criterion([b[e] for e in shared])
    if crit_a != crit_b:
        raise SystemExit(
            f"INVALID pairing -- {root_a.name} is scored on "
            f"{_CRITERION_LABEL.get(crit_a, crit_a)} and {root_b.name} on "
            f"{_CRITERION_LABEL.get(crit_b, crit_b)}. The two numbers answer "
            "different questions."
        )
    _key = "SR"
    print(
        f"\n=== PAIRED on {len(shared)} shared episodes, "
        f"{_CRITERION_LABEL.get(crit_a, crit_a)} "
        f"({root_a.name} vs {root_b.name}) ==="
    )
    for name, D in ((root_a.name, a), (root_b.name, b)):
        bt: Counter = Counter()
        bs: Counter = Counter()
        for eid in shared:
            m = D[eid]
            bk = m.get("referent_bucket") or "?"
            bt["all"] += 1
            bs["all"] += bool(m.get(_key))
            bt[bk] += 1
            bs[bk] += bool(m.get(_key))
        line = "   ".join(
            _label(k, bs[k], bt[k]) for k in ("all", *_BUCKETS) if bt[k]
        )
        print(f"{name:18s} {line}")


def main(argv: list[str]) -> int:
    rest = list(argv[1:])
    only = only_from = None
    if "--episodes-of" in rest:
        i = rest.index("--episodes-of")
        if i + 1 >= len(rest):
            print("--episodes-of needs a run root")
            return 2
        only_from = Path(rest[i + 1])
        del rest[i:i + 2]
        only = _rows.scored_episode_ids(only_from)
        if not only:
            print(f"--episodes-of {only_from}: scores no episode; refusing")
            return 2
    args = [Path(a) for a in rest]
    if not args:
        print(__doc__)
        return 2
    for root in args:
        if only_from is not None:
            print(f"\nover the {len(only)} episodes {only_from} scores")
        report(root, only)
    # A paired read restricted to a third root's episodes is a question this
    # reader is not asked; the restriction takes the single-root path only.
    if len(args) == 2 and only is None:
        paired(args[0], args[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
