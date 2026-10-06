#!/usr/bin/env python3
"""Paired A/B report: the delta, its bootstrap CI, McNemar, and the flip counts.

Every SR delta the paper states passes through here. ``run_report`` prints each
arm's SR; this pairs the two arms episode by episode, so the delta carries an
interval, the discordant pairs carry a test, and the success->fail count (the
episodes the treatment lost) is printed beside the net.

Two entry points:
  * ``ab_stats(pairs)``: the library core. ``pairs`` is a list of
    ``(bit_a, bit_b)`` in {0, 1} over the shared episodes. Returns both rates,
    the delta, a seeded percentile bootstrap CI on it, McNemar (exact binomial
    p over the discordant pairs), and the four cells of the 2x2 table.
  * the CLI: pair two run roots by episode id and print the verdict.

What two arms must share, read off each root's ``run_manifest.json``:

  selection  split, seed, offset, limit, and the hash of the selected ids.
             Identical, or one window nested in the other under the same split
             and seed (the full run against a 1,000-episode arm), in which case
             the pairing covers the inner window's episodes.
  bake       the tile bake's name and content hash.
  model      the served model id and its tokenizer build.

A mismatch in any of the three refuses, because the two numbers would answer
different questions; ``--allow-mismatch <class>`` overrides one class and the
report says so. What an arm comparison varies by design is printed, never
refused: the config keys that differ (the arm itself), the arm env flags, the
method stamp, and the code commit when the two arms ran at different commits.

Usage:
  python -m benchmarks.citynav.analysis.ab_report <run_a> <run_b> [--label "..."]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path


from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run_manifest import MANIFEST_NAME, ManifestIdentityError, load_manifest


def _bootstrap_ci(
    diffs: list[float], *, iters: int = 10000, seed: int = 12345, alpha: float = 0.05,
    stat: str = "mean",
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean (or median) of per-episode (b - a).

    Deterministic (seeded) so a re-run reproduces the interval. Pure stdlib.
    ``stat="median"`` is for the continuous metrics (NE), whose tail of 1 km
    misses drags a mean far off the typical episode.
    """
    import random
    import statistics

    n = len(diffs)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        draw = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.median(draw) if stat == "median" else sum(draw) / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (lo, hi)


def _mcnemar(pairs: list[tuple[int, int]]) -> dict:
    """McNemar's test over the discordant pairs.

    b = A-success & B-fail (losses), c = A-fail & B-success (wins). Under the
    null each discordant pair is a fair coin, so b ~ Binomial(b + c, 1/2), and
    the two-sided exact p is 2 * P(X <= min(b, c)), capped at 1. That is the
    p reported, at every b + c (``method: exact_binomial``): the sum is done in
    integers, so it is exact and cheap at any size a run produces, and it holds
    at the small counts where the chi-square approximation does not.

    The continuity-corrected chi-square rides beside it for reference:
    ``chi2_cc = max(0, |b - c| - 1)^2 / (b + c)``, with its chi2(1) tail
    ``erfc(sqrt(chi2_cc / 2))``. At a tie ``|b - c| - 1`` is negative, and the
    max keeps the statistic at 0 rather than squaring the correction into
    evidence against the null.
    """
    b = sum(1 for a, bb in pairs if a == 1 and bb == 0)  # success->fail
    c = sum(1 for a, bb in pairs if a == 0 and bb == 1)  # fail->success
    n = b + c
    if n == 0:
        return {"b_loss": 0, "c_win": 0, "p_value": 1.0, "method": "none",
                "chi2_cc": 0.0, "chi2_cc_p": 1.0}
    tail = Fraction(sum(math.comb(n, i) for i in range(min(b, c) + 1)), 2 ** n)
    p = float(min(Fraction(1), 2 * tail))
    chi2 = max(0, abs(b - c) - 1) ** 2 / n
    return {
        "b_loss": b,
        "c_win": c,
        "p_value": p,
        "method": "exact_binomial",
        "chi2_cc": round(chi2, 3),
        "chi2_cc_p": math.erfc(math.sqrt(chi2 / 2)),
    }


def ab_stats(
    pairs: list[tuple[int, int]],
    *,
    label: str = "",
    metric: str = "SR",
) -> dict:
    """Paired statistics over (a, b) in {0,1}. The shared-set core.

    ``metric`` names which bit was paired (SR, OSR). The arithmetic is the
    same either way; the name keeps an OSR delta from printing under an SR
    heading. The four cells are the paired 2x2 table: ``both_success`` and
    ``both_fail`` beside the two discordant counts McNemar tests."""
    n = len(pairs)
    sr_a = sum(a for a, _ in pairs) / n if n else float("nan")
    sr_b = sum(b for _, b in pairs) / n if n else float("nan")
    diffs = [float(b - a) for a, b in pairs]
    lo, hi = _bootstrap_ci(diffs)
    mc = _mcnemar(pairs)
    return {
        "label": label,
        "metric": metric,
        "n": n,
        "SR_a": round(sr_a, 4),
        "SR_b": round(sr_b, 4),
        "delta": round(sr_b - sr_a, 4),
        "delta_ci95": [round(lo, 4), round(hi, 4)],
        "wins_fail_to_success": mc["c_win"],
        "losses_success_to_fail": mc["b_loss"],
        "both_success": sum(1 for a, b in pairs if a == 1 and b == 1),
        "both_fail": sum(1 for a, b in pairs if a == 0 and b == 0),
        "mcnemar": mc,
        "significant_95": bool(mc["p_value"] < 0.05),
    }


def paired_continuous(
    pairs: list[tuple[float, float]],
    *,
    label: str = "",
    metric: str = "",
    boot_seed: int = 12345,
) -> dict:
    """Paired Wilcoxon signed-rank on a CONTINUOUS metric (e.g. ``ne_pos_to_goal``).

    A 20 m success cut discards most of a distance's information, so a run can
    move the distribution while SR barely moves; this reads the distance.

    The MEDIAN of the per-episode difference is the reported point (the
    statistic Wilcoxon tests is the symmetry of the signed ranks, and the mean
    is dragged by a handful of 1 km misses). Both the median and the mean carry
    the same seeded percentile bootstrap CI the SR delta uses. scipy supplies
    only the exact/normal signed-rank p."""
    import statistics

    from scipy.stats import wilcoxon

    n = len(pairs)
    diffs = [float(b - a) for a, b in pairs]
    nz = [d for d in diffs if d != 0.0]
    med_lo, med_hi = _bootstrap_ci(diffs, seed=boot_seed, stat="median")
    mean_lo, mean_hi = _bootstrap_ci(diffs, seed=boot_seed)
    p = float(wilcoxon(diffs).pvalue) if nz else float("nan")
    med = statistics.median(diffs) if n else float("nan")
    return {
        "label": label,
        "metric": metric,
        "n": n,
        "mean_a": round(sum(a for a, _ in pairs) / n, 4) if n else float("nan"),
        "mean_b": round(sum(b for _, b in pairs) / n, 4) if n else float("nan"),
        "median_delta": round(med, 4),
        "median_delta_ci95": [round(med_lo, 4), round(med_hi, 4)],
        "mean_delta": round(sum(diffs) / n, 4) if n else float("nan"),
        "mean_delta_ci95": [round(mean_lo, 4), round(mean_hi, 4)],
        "n_nonzero": len(nz),
        "n_improved": sum(1 for d in nz if d < 0),
        "n_worsened": sum(1 for d in nz if d > 0),
        "wilcoxon_p": p,
        "significant_95": bool(p < 0.05),
    }


def render_continuous(st: dict) -> str:
    ci = st["median_delta_ci95"]
    mci = st["mean_delta_ci95"]
    sig = "SIGNIFICANT" if st["significant_95"] else "not significant"
    return (
        f"paired {st['metric']} ({st['label']}): n={st['n']}  "
        f"mean_a={st['mean_a']:.2f}  mean_b={st['mean_b']:.2f}\n"
        f"  mean   Δ={st['mean_delta']:+.2f}  "
        f"95%CI[{mci[0]:+.2f},{mci[1]:+.2f}]\n"
        f"  median Δ={st['median_delta']:+.2f}  "
        f"95%CI[{ci[0]:+.2f},{ci[1]:+.2f}]  "
        f"improved={st['n_improved']}  worsened={st['n_worsened']}  "
        f"ties={st['n'] - st['n_nonzero']}\n"
        f"  Wilcoxon signed-rank p={st['wilcoxon_p']:.4g} -> {sig}"
    )


def render(st: dict) -> str:
    ci = st["delta_ci95"]
    sig = "SIGNIFICANT" if st["significant_95"] else "not significant"
    m = st.get("metric", "SR")
    return (
        f"A/B paired ({st['label']}): n={st['n']}  "
        f"{m}_a={st['SR_a']:.3f}  {m}_b={st['SR_b']:.3f}  "
        f"Δ={st['delta']:+.3f}  95%CI[{ci[0]:+.3f},{ci[1]:+.3f}]\n"
        f"  only A succeeds (losses)={st['losses_success_to_fail']}  "
        f"only B succeeds (wins)={st['wins_fail_to_success']}  "
        f"both succeed={st['both_success']}  neither={st['both_fail']}\n"
        f"  McNemar p={st['mcnemar']['p_value']:.4g} ({st['mcnemar']['method']}; "
        f"chi2_cc={st['mcnemar']['chi2_cc']} p={st['mcnemar']['chi2_cc_p']:.4g}) -> {sig}"
    )


# --- what the two arms share ----------------------------------------------------

#: The classes a pairing refuses on, each a list of manifest key paths.
REQUIRED: dict[str, tuple[tuple[str, ...], ...]] = {
    "selection": (
        ("split",),
        ("selection", "sample_seed"),
        ("selection", "sample_offset"),
        ("selection", "limit"),
        ("selection", "selection_sha"),
    ),
    "bake": (
        ("perception", "tile_bake"),
        ("perception", "bake_sha256"),
    ),
    "model": (
        ("endpoints", "model_id"),
        ("endpoints", "tokenizer"),
    ),
}


def _get(d: dict, keypath: tuple[str, ...]):
    cur = d
    for k in keypath:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _short(value) -> str:
    """A value as printed: a hash to its first 12 characters."""
    text = str(value)
    return text[:12] if len(text) >= 32 and text.isalnum() else text


def _window(manifest: dict) -> tuple[int, float]:
    """The ``[start, end)`` slice of the seeded shuffle a run drew."""
    sel = manifest.get("selection") or {}
    start = int(sel.get("sample_offset") or 0)
    limit = int(sel.get("limit") or 0)
    return start, (start + limit if limit > 0 else math.inf)


def _flatten(d, prefix: str = "") -> dict[str, object]:
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, object] = {}
    for k, v in d.items():
        out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def config_key_diff(manifest_a: dict, manifest_b: dict) -> list[str]:
    """``key: A -> B`` for every key the two runs' resolved configs disagree on."""
    ca = _flatten(manifest_a.get("config_resolved") or {})
    cb = _flatten(manifest_b.get("config_resolved") or {})
    absent = "<absent>"
    return [
        f"{k}: {ca.get(k, absent)!r} -> {cb.get(k, absent)!r}"
        for k in sorted(set(ca) | set(cb))
        if ca.get(k, absent) != cb.get(k, absent)
    ]


@dataclass
class Comparison:
    """How two runs relate, class by class."""

    #: class -> the key paths that differ or are unrecorded on either side.
    mismatched: dict[str, list[str]] = field(default_factory=dict)
    #: One line per class saying what the two runs share.
    shared: dict[str, str] = field(default_factory=dict)
    #: Set when the selections differ only by one window nesting in the other.
    nested: str | None = None
    #: What an arm varies by design: printed, never refused.
    listed: list[str] = field(default_factory=list)


def compare(manifest_a: dict, manifest_b: dict) -> Comparison:
    """What the two runs share, what refuses, and what the arm varies."""
    out = Comparison()
    for cls, keys in REQUIRED.items():
        bad = []
        for kp in keys:
            va, vb = _get(manifest_a, kp), _get(manifest_b, kp)
            if va is None or vb is None:
                bad.append(f"{'.'.join(kp)} unrecorded: A={va!r} B={vb!r}")
            elif va != vb:
                bad.append(f"{'.'.join(kp)}: A={va!r} B={vb!r}")
        if bad:
            out.mismatched[cls] = bad
        else:
            out.shared[cls] = " ".join(_short(_get(manifest_a, kp)) for kp in keys)

    # A strictly nested window under one split and seed names a subset of the
    # outer run's episodes, so the pairing covers the inner run's episodes and
    # means one thing. The same window under a different selection hash is a
    # different split file, and stays a mismatch.
    if "selection" in out.mismatched:
        same_draw = all(
            _get(manifest_a, kp) is not None and _get(manifest_a, kp) == _get(manifest_b, kp)
            for kp in (("split",), ("selection", "sample_seed"))
        )
        (a0, a1), (b0, b1) = _window(manifest_a), _window(manifest_b)
        nests = (a0 <= b0 and b1 <= a1) or (b0 <= a0 and a1 <= b1)
        if same_draw and nests and (a0, a1) != (b0, b1):
            inner = "B" if (a0 <= b0 and b1 <= a1) else "A"
            out.nested = (
                f"{manifest_a.get('split')} seed {_get(manifest_a, ('selection', 'sample_seed'))}: "
                f"A draws [{a0}, {a1}), B draws [{b0}, {b1}); "
                f"the pairing covers {inner}'s episodes"
            )
            del out.mismatched["selection"]

    if manifest_a.get("git_commit") != manifest_b.get("git_commit"):
        out.listed.append(
            f"code commit: A={manifest_a.get('git_commit')} B={manifest_b.get('git_commit')}"
        )
    for side, m in (("A", manifest_a), ("B", manifest_b)):
        if m.get("git_dirty"):
            out.listed.append(f"code: {side} ran from a dirty tree")
    out.listed += [f"config {line}" for line in config_key_diff(manifest_a, manifest_b)]
    for section, label in (("search_env_flags", "arm env"), ("method", "method")):
        fa, fb = _flatten(manifest_a.get(section) or {}), _flatten(manifest_b.get(section) or {})
        out.listed += [
            f"{label} {k}: {fa.get(k)!r} -> {fb.get(k)!r}"
            for k in sorted(set(fa) | set(fb))
            if fa.get(k) != fb.get(k) and k != "SEARCH_CITYNAV_TILES"
        ]
    pa, pb = _get(manifest_a, ("prompts", "prompt_sha256")), _get(manifest_b, ("prompts", "prompt_sha256"))
    if pa != pb:
        out.listed.append(f"prompts sha256: A={str(pa)[:12]} B={str(pb)[:12]}")
    return out


def _manifest(root: Path) -> dict:
    try:
        return load_manifest(root / MANIFEST_NAME)
    except (OSError, ValueError, ManifestIdentityError) as exc:
        raise SystemExit(f"{root}: no readable {MANIFEST_NAME} ({exc}); nothing to compare") from exc


def _bits(read: _rows.Scored, key: str = "SR") -> dict[str, int]:
    """Binary metric bit per scored episode, through the canonical read.
    ``key`` names which served bit (SR, OSR); it is never recomputed from
    poses."""
    return {eid: int(bool(m.get(key))) for eid, m in read.metrics.items()}


def _continuous(read: _rows.Scored, key: str) -> dict[str, float]:
    """A served continuous metric per scored episode, same pick. An episode
    whose pick carries no value is absent rather than defaulted: a 0.0 fill on
    a distance reads as a perfect landing."""
    scored = read.metrics
    return {eid: float(m[key]) for eid, m in scored.items() if m.get(key) is not None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_a", type=Path, help="baseline run root")
    ap.add_argument("run_b", type=Path, help="treatment run root")
    ap.add_argument("--label", default=None)
    ap.add_argument("--allow-mismatch", action="append", default=[], choices=sorted(REQUIRED),
                    help="pair across a differing selection, bake or model (repeatable); "
                         "the report names what differs")
    ap.add_argument("--min-overlap-frac", type=float, default=0.8,
                    help="refuse if shared/min(n_a,n_b) is below this (seed/limit mismatch)")
    ap.add_argument("--allow-low-overlap", action="store_true")
    ap.add_argument("--dump-flips", default=None, metavar="FILE",
                    help="write the flip lists as JSON: {wins: [...], losses: [...]}; "
                         "wins are fail(A)->success(B), losses success(A)->fail(B)")
    ap.add_argument("--subset", default=None, metavar="FILE",
                    help="episode-id list file (one per line): pair and test only these "
                         "episodes, reported beside the full-set headline")
    ap.add_argument("--metric", default="SR", metavar="KEY",
                    help="which served binary metric to pair on (SR, OSR)")
    ap.add_argument("--continuous", default=None, metavar="KEY",
                    help="also run a paired Wilcoxon signed-rank on a continuous served "
                         "metric (ne_pos_to_goal)")
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
    label = args.label or f"{args.run_a.name} vs {args.run_b.name}"
    # With --json the JSON is the whole output.
    say = (lambda *_a, **_k: None) if args.json else print

    cmp = compare(_manifest(args.run_a), _manifest(args.run_b))
    say(f"A: {args.run_a}\nB: {args.run_b}")
    for cls in REQUIRED:
        if cls in cmp.shared:
            say(f"{cls}: identical ({cmp.shared[cls]})")
    if cmp.nested:
        say(f"selection: nested ({cmp.nested})")
    refused = {c: v for c, v in cmp.mismatched.items() if c not in args.allow_mismatch}
    for cls, lines in cmp.mismatched.items():
        tag = "OVERRIDDEN" if cls in args.allow_mismatch else "MISMATCH"
        say(f"{cls}: *** {tag} ***\n  - " + "\n  - ".join(lines))
    if refused:
        raise SystemExit(
            "not a paired comparison: the runs differ in "
            + ", ".join(sorted(refused))
            + ", so the two numbers answer different questions "
            "(--allow-mismatch <class> overrides one class)"
        )
    say("what the arms vary:" + ("".join(f"\n  - {line}" for line in cmp.listed) or " nothing"))

    read_a = _rows.load_scored(args.run_a, allow_partial=args.allow_partial)
    read_b = _rows.load_scored(args.run_b, allow_partial=args.allow_partial)
    say(f"A {_rows.selection_line(read_a)}\nB {_rows.selection_line(read_b)}")
    a = _bits(read_a, args.metric)
    b = _bits(read_b, args.metric)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("no shared scored episodes between the two runs")

    # A low shared/total overlap means the selections disagree, not noise.
    # Assessed on the full pairing, before any --subset narrowing.
    min_n = min(len(a), len(b)) or 1
    if len(shared) < args.min_overlap_frac * min_n and not args.allow_low_overlap:
        raise SystemExit(
            f"low paired overlap shared={len(shared)} / min(n)={min_n} "
            f"(< {args.min_overlap_frac:.0%}): the selections disagree; "
            "pass --allow-low-overlap to override"
        )

    if args.subset:
        want = {ln.strip() for ln in Path(args.subset).read_text().splitlines() if ln.strip()}
        n_before = len(shared)
        shared = [e for e in shared if e in want]
        say(f"subset filter: {len(shared)}/{n_before} shared episodes "
              f"(subset file lists {len(want)})")
        if not shared:
            raise SystemExit("no shared scored episodes inside --subset")

    st = ab_stats([(a[e], b[e]) for e in shared], label=label, metric=args.metric)
    if args.dump_flips:
        flips = {
            "wins": [e for e in shared if a[e] == 0 and b[e] == 1],
            "losses": [e for e in shared if a[e] == 1 and b[e] == 0],
        }
        Path(args.dump_flips).write_text(json.dumps(flips, indent=1))
        say(f"-> flips dumped to {args.dump_flips} "
              f"(wins={len(flips['wins'])} losses={len(flips['losses'])})")
    if args.json:
        _rows.print_json({
            "A": str(args.run_a), "B": str(args.run_b), "shared": cmp.shared,
            "nested": cmp.nested, "mismatched": cmp.mismatched, "listed": cmp.listed,
            "unpaired_a": len(set(a) - set(b)), "unpaired_b": len(set(b) - set(a)),
            "paired": st,
        })
        return 0
    print(render(st))
    print(f"shared={len(shared)}  only_a={len(set(a) - set(b))}  only_b={len(set(b) - set(a))}")
    if args.continuous:
        ca = _continuous(read_a, args.continuous)
        cb = _continuous(read_b, args.continuous)
        ids = [e for e in shared if e in ca and e in cb]
        if len(ids) < 0.9 * len(shared):
            raise SystemExit(
                f"--continuous {args.continuous}: only {len(ids)}/{len(shared)} "
                "shared episodes carry the key on both sides; a paired test over a "
                "silently shrunken set is not the test that was asked for"
            )
        print(render_continuous(paired_continuous(
            [(ca[e], cb[e]) for e in ids], label=label, metric=args.continuous)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
