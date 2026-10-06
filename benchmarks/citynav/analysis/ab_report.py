#!/usr/bin/env python3
"""Paired A/B report: the delta, its bootstrap CI, McNemar, and the 2x2 counts.

Every SR delta the paper states passes through here. ``run_report`` prints each
arm's SR; this pairs the two arms episode by episode, so the delta carries an
interval, the discordant pairs carry a test, and the four cells of the paired
2x2 table are printed by arm name (``only A (<name>) succeeds``), so neither
arm reads as the treatment.

Two entry points:
  * ``ab_stats(pairs)``: the library core. ``pairs`` is a list of
    ``(bit_a, bit_b)`` in {0, 1} over the shared episodes. Returns both rates,
    the delta ``B - A``, a seeded percentile bootstrap CI on it, McNemar
    (exact binomial p over the discordant pairs), and the four cells.
  * the CLI: pair two run roots by episode id and print the verdict.

What two arms must share, read off each root's ``run_manifest.json``:

  selection  split, seed, offset, limit, and the hash of the selected ids.
             Identical, or one window nested in the other under the same split
             and seed (the full run against a 1,000-episode arm), in which case
             the pairing covers the inner window's episodes.
  bake       the tile bake's name and content hash.
  model      the served model id and its tokenizer build.
  inputs     the sha256 of the episode split and of the answer key.

A mismatch in any of the four refuses, because the two numbers would answer
different questions; ``--allow-mismatch <class>`` overrides one class and the
report says so. Each arm is read through ``rows.load_scored``, so a run that
scores fewer episodes than it selected is refused unless ``--allow-partial``;
both arms' rows must carry one success criterion (``run_report``'s check),
never overridden; and the pairing must cover every episode the inner
selection scores. What an arm comparison varies by design is printed, never
refused: the config keys that differ (the arm itself), the arm env flags, the
method stamp, and the code commit when the two arms ran at different commits.
``--json`` prints the comparison and the paired statistics as JSON.

Usage:
  python -m benchmarks.citynav.analysis.ab_report <run_a> <run_b>
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.run_report import run_criterion
from benchmarks.citynav.run_manifest import (
    MANIFEST_NAME,
    ManifestIdentityError,
    load_manifest,
)
from benchmarks.citynav.paths import load_env


def _bootstrap_ci(
    diffs: list[float], *, iters: int = 10000, seed: int = 12345, alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of per-episode (b - a).

    Deterministic (seeded) so a re-run reproduces the interval. Pure stdlib.
    """
    n = len(diffs)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (lo, hi)


def _mcnemar(pairs: list[tuple[int, int]]) -> dict:
    """McNemar's test over the discordant pairs.

    b = A succeeds and B fails, c = A fails and B succeeds. Under the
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
    b = sum(1 for a, bb in pairs if a == 1 and bb == 0)  # only A succeeds
    c = sum(1 for a, bb in pairs if a == 0 and bb == 1)  # only B succeeds
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0, "method": "none",
                "chi2_cc": 0.0, "chi2_cc_p": 1.0}
    tail = Fraction(sum(math.comb(n, i) for i in range(min(b, c) + 1)), 2 ** n)
    p = float(min(Fraction(1), 2 * tail))
    chi2 = max(0, abs(b - c) - 1) ** 2 / n
    return {
        "b": b,
        "c": c,
        "p_value": p,
        "method": "exact_binomial",
        "chi2_cc": round(chi2, 3),
        "chi2_cc_p": math.erfc(math.sqrt(chi2 / 2)),
    }


def ab_stats(pairs: list[tuple[int, int]], *, a: str = "A", b: str = "B") -> dict:
    """Paired statistics over (bit_a, bit_b) in {0,1}. The shared-set core.

    ``a`` and ``b`` name the arms. The four cells are the paired 2x2 table:
    the two discordant counts McNemar tests (``only_a_succeeds``,
    ``only_b_succeeds``) beside ``both_succeed`` and ``neither_succeeds``."""
    n = len(pairs)
    sr_a = sum(x for x, _ in pairs) / n if n else float("nan")
    sr_b = sum(y for _, y in pairs) / n if n else float("nan")
    lo, hi = _bootstrap_ci([float(y - x) for x, y in pairs])
    mc = _mcnemar(pairs)
    return {
        "A": a,
        "B": b,
        "n": n,
        "SR_a": round(sr_a, 4),
        "SR_b": round(sr_b, 4),
        "delta": round(sr_b - sr_a, 4),
        "delta_ci95": [round(lo, 4), round(hi, 4)],
        "only_a_succeeds": mc["b"],
        "only_b_succeeds": mc["c"],
        "both_succeed": sum(1 for x, y in pairs if x == 1 and y == 1),
        "neither_succeeds": sum(1 for x, y in pairs if x == 0 and y == 0),
        "mcnemar": mc,
        "significant_95": bool(mc["p_value"] < 0.05),
    }


def render(st: dict) -> str:
    ci = st["delta_ci95"]
    sig = "SIGNIFICANT" if st["significant_95"] else "not significant"
    a, b = f"A ({st['A']})", f"B ({st['B']})"
    return (
        f"A/B paired: n={st['n']}  SR {a}={st['SR_a']:.3f}  SR {b}={st['SR_b']:.3f}  "
        f"Δ (B - A)={st['delta']:+.3f}  95%CI[{ci[0]:+.3f},{ci[1]:+.3f}]\n"
        f"  only {a} succeeds={st['only_a_succeeds']}  only {b} succeeds={st['only_b_succeeds']}  "
        f"both succeed={st['both_succeed']}  neither={st['neither_succeeds']}\n"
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
    "inputs": (
        ("inputs", "split_sha256"),
        ("inputs", "answer_key_sha256"),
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
    #: The arm whose selection the pairing covers: "A" or "B" when one window
    #: nests in the other, "both" when the selections are identical, ``None``
    #: when the selection class is a mismatch.
    inner: str | None = None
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
            out.inner = inner
            out.nested = (
                f"{manifest_a.get('split')} seed {_get(manifest_a, ('selection', 'sample_seed'))}: "
                f"A draws [{a0}, {a1}), B draws [{b0}, {b1}); "
                f"the pairing covers {inner}'s episodes"
            )
            del out.mismatched["selection"]
    elif "selection" in out.shared:
        out.inner = "both"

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


def _bits(read: _rows.Scored) -> dict[str, int]:
    """The SR bit per scored episode, through the canonical read; never
    recomputed from poses."""
    return {eid: int(bool(m.get("SR"))) for eid, m in read.metrics.items()}


def main(argv: list[str] | None = None) -> int:
    load_env()
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_a", type=Path, help="one arm's run root (A)")
    ap.add_argument("run_b", type=Path, help="the other arm's run root (B)")
    ap.add_argument("--allow-mismatch", action="append", default=[], choices=sorted(REQUIRED),
                    help="pair across a differing selection, bake, model or inputs "
                         "(repeatable); the report names what differs")
    _rows.add_allow_partial(ap)
    _rows.add_json(ap)
    args = ap.parse_args(argv)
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
    criteria = {run_criterion(list(r.metrics.values())) for r in (read_a, read_b) if r.metrics}
    if len(criteria) > 1:
        raise SystemExit(
            f"the arms were scored under different success criteria {sorted(criteria)}; "
            "their SRs answer different questions"
        )
    a, b = _bits(read_a), _bits(read_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("no shared scored episodes between the two runs")
    # Under one selection, or one nested in the other, the pairing covers the
    # inner selection's every episode; one it misses is a pair the read lost.
    inner = {"A": set(a), "B": set(b), "both": set(a) | set(b)}.get(cmp.inner or "")
    unpaired = sorted(inner - set(shared)) if inner is not None else []
    if unpaired and not args.allow_partial:
        raise SystemExit(
            f"the pairing misses {len(unpaired)} of the {len(inner)} episodes the inner "
            f"selection scores (first: {unpaired[0]}); pass --allow-partial to pair the "
            f"{len(shared)} both arms score"
        )

    st = ab_stats([(a[e], b[e]) for e in shared], a=args.run_a.name, b=args.run_b.name)
    if args.json:
        _rows.print_json({
            "A": str(args.run_a), "B": str(args.run_b), "shared": cmp.shared,
            "nested": cmp.nested, "mismatched": cmp.mismatched, "listed": cmp.listed,
            "selection_a": _rows.selection_line(read_a),
            "selection_b": _rows.selection_line(read_b),
            "unpaired_a": len(set(a) - set(b)), "unpaired_b": len(set(b) - set(a)),
            "paired": st,
        })
        return 0
    print(render(st))
    print(f"paired={len(shared)}  scored by A alone={len(set(a) - set(b))}  "
          f"scored by B alone={len(set(b) - set(a))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
