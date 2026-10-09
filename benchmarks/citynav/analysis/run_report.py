"""The headline report for one run root: Table I's SR, OSR and SPL, and what sits behind them.

Every figure is over the episodes ``rows.load_scored`` scores, from the
runner's own ``SR`` and ``OSR`` (never recomputed from poses). Beside the
headline: SR's 95% intervals (Wilson's, and a bootstrap that resamples
targets) and SR by city, pre-takeoff aborts and crashes (both scored
failures), SR given entry, SR by selected-node provenance (the method's
runs), SR by the extensions the Judge used and by the tier that committed,
upstream's NE, the cost block with the worker hours spent perceiving and
the requests cancelled before the serve reported their usage (and a
baseline's call modes), and what the transport, the segmenter and the round
deadline cost without failing an episode. ``--episodes-of <root>`` reports one run over
another run's scored episodes.

Usage:
    python -m benchmarks.citynav.analysis.run_report <root> [<root> ...]
    python -m benchmarks.citynav.analysis.run_report <full root> --episodes-of <arm root>
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.analysis.rows import pct
from benchmarks.citynav.paths import REPO_ROOT, load_env


def _local_bake_dir(resolved: str | None) -> Path | None:
    """This repo's copy of the tiles dir a run recorded flying: the longest
    tail of the recorded absolute path that is a directory here
    (``/scratch/<user>/WORLDS/tiles/x`` resolves to ``tiles/x``)."""
    if not resolved:
        return None
    parts = PurePosixPath(resolved).parts
    for i in range(1, len(parts)):
        cand = REPO_ROOT.joinpath(*parts[i:])
        if cand.is_dir():
            return cand
    return None


#: The inputs besides the bake a run is scored against, as ``inputs_section``
#: stamps them: the episode split and the ortho rasters.
_INPUT_KEYS = (
    ("split_sha256", "split"),
    ("ortho_rasters", "ortho rasters"),
)
#: Where ``inputs_section`` looked for each input.
_INPUT_PLACES = ("split_file", "ortho_rasters_dir")


def bake_line(root: Path) -> str:
    """One line saying whether this run's inputs (bake, split, ortho rasters'
    ``SHA256SUMS`` entries) match the ones on disk now, by content, and
    whether the split is the paper's. A missing stamp or local file reads
    unverified or unknown, never a pass."""
    from benchmarks.citynav import paths
    from benchmarks.citynav.run_manifest import blocks_of, inputs_section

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
    ids = (manifest.get("selection") or {}).get("episode_ids") or []
    ours = inputs_section(str(manifest.get("split") or ""), blocks=blocks_of(ids))
    differ = [label for key, label in _INPUT_KEYS if ours.get(key) and ours[key] != run_inputs[key]]
    if differ:
        return (
            f"bake: *** MISMATCH *** bake {stamped[:12]} matches, but the "
            f"{' and '.join(differ)} here {'differs' if differ == ['split'] else 'differ'} "
            "from the run's. The SR below was scored "
            f"against other inputs; it is not comparable to a number scored against these."
        )
    absent = [(label, ours[where]) for (key, label), where in zip(_INPUT_KEYS, _INPUT_PLACES)
              if not ours.get(key)]
    if absent:
        return (f"bake: UNKNOWN (bake {stamped[:12]} matches; "
                + "; ".join(f"no local {label} to check under {where}" for label, where in absent)
                + ")")
    papers = paths.UPSTREAM_SPLIT_SHA256.get(str(manifest.get("split") or ""))
    not_papers = "; the split is NOT the paper's" if papers and run_inputs["split_sha256"] != papers else ""
    return (f"bake: verified {stamped[:12]} ({local}); split and "
            f"{len(ours['ortho_rasters'])} ortho rasters' SHA256SUMS entries match{not_papers}")


@dataclass(frozen=True)
class Cost:
    """What an arm's scored episodes spent, as Table III reports it, over
    EVERY scored episode: per-episode MEAN input and generated tokens, the
    MEDIAN requests (and tokens), and worker hours as the SUM of the
    episodes' wall clocks (worker time, not elapsed). A scored row without
    ``llm_usage`` or ``metrics.wall_s`` is refused."""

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
    # The serve's prefix-cache hit rate: ``llm_usage.cached_tokens`` over
    # ``prompt_tokens``, summed over the episodes whose row carries the
    # count; ``None`` when none does.
    cache_hit_rate: float | None
    cache_episodes: int


def cost(episodes: dict) -> Cost:
    """The cost statistics over every scored episode (``rows.load_scored``)."""
    landed = list(episodes.values())
    unrecorded = [a.episode_id for a in landed if not isinstance(a.row.get("llm_usage"), dict)]
    unclocked = [a.episode_id for a in landed
                 if not isinstance(a.metrics.get("wall_s"), (int, float))]
    for ids, what in ((unrecorded, "an llm_usage record"), (unclocked, "a metrics.wall_s wall clock")):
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
    counted = [u for u in usage if isinstance(u.get("cached_tokens"), (int, float))]
    counted_prompt = sum(int(u.get("prompt_tokens") or 0) for u in counted)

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
        worker_h=sum(float(a.metrics["wall_s"]) for a in landed) / 3600.0,
        cache_hit_rate=(sum(float(u["cached_tokens"]) for u in counted) / counted_prompt
                        if counted_prompt else None),
        cache_episodes=len(counted),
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
        "prefix cache hit rate=" + (
            "n/a (no row carries llm_usage.cached_tokens)" if c["cache_hit_rate"] is None
            else f"{100 * c['cache_hit_rate']:.1f}% (cached input over input, "
                 f"{c['cache_episodes']} episodes)"),
    ]


def outcome_counts(episodes: dict) -> dict[str, int]:
    """The scored episodes that ended without a flown commit, by how.

    ``crashed``: the runner's attempt raised outside the infrastructure and
    landed as a scored failure (``status: crashed``). ``aborted``: no commit
    and no flight, the pre-takeoff abort (``commit_path: none``, zero steps,
    and a track that never left the start; a flight row's steps are the
    stops it observed). ``no_commit``: every non-crashed episode that committed nothing,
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
            out["aborted"] += is_preflight_abort(a)
    return out


def is_preflight_abort(a) -> bool:
    """The pre-takeoff abort: no commit, zero steps, and a track that never
    left the start (:func:`outcome_counts`)."""
    return (not _rows.is_crashed(a.row) and _rows.commits_nothing(a.row)
            and not a.metrics.get("steps_taken") and len(a.row.get("visited_xy") or [None]) <= 1)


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


#: What the transport, the segmenter and the stop round's deadline cost an
#: episode without failing it, as its row counts it: ``(label, where, key)``.
_TRANSPORT_COUNTERS = (
    ("reasoners lost to transport", "metrics", "reasoners_lost_to_transport"),
    ("stop rounds lost to transport", "metrics", "stop_rounds_lost_to_transport"),
    ("late stop results", "metrics", "late_stop_results"),
    ("SAHI tiles failed", "metrics", "sam_tiles_failed"),
    ("calls the serve outlasted", "llm_usage", "transport_failures"),
    # Ridden out (:data:`_RIDDEN_OUT`): attempts sent again.
    ("attempts timed out", "llm_usage", "timed_out"),
    ("attempts retried", "llm_usage", "transport_retries"),
)
_RIDDEN_OUT = frozenset({"timed_out", "transport_retries"})


def _counter(a, where: str, key: str) -> int:
    section = a.metrics if where == "metrics" else (a.row.get(where) or {})
    value = section.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def transport_costs(episodes: dict) -> dict:
    """Each counter's total and the episodes it touched, over the scored
    episodes, and SR over two subsets: the episodes nothing was lost in
    (every counter but the timeouts and the retries zero) and the ones no
    transport fault touched at all. A row without a counter counts it zero."""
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


def wilson(k: int, n: int) -> tuple[float, float]:
    """The Wilson score 95% interval on ``k`` successes in ``n``; NaN when ``n`` is 0."""
    z = 1.96
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n))


#: The clustered bootstrap's resamples and seed: a re-run reproduces the interval.
_BOOTSTRAP_ITERS, _BOOTSTRAP_SEED = 2000, 12345


def sr_interval(episodes: dict) -> dict:
    """SR's 95% intervals: Wilson's over the episodes, and a percentile
    bootstrap that resamples TARGETS (one ``map_name`` and ``target_xy``),
    since episodes that share a target are not independent."""
    clusters: dict[tuple, list[int]] = {}
    for a in episodes.values():
        key = (a.row.get("map_name"), tuple(a.row.get("target_xy") or ()))
        cell = clusters.setdefault(key, [0, 0])
        cell[0] += 1
        cell[1] += bool(a.metrics.get("SR"))
    # Targets in a canonical order: the seeded resample does not depend on the ledger's order.
    cells = [clusters[key] for key in sorted(clusters, key=repr)]
    ns = [c[0] for c in cells]
    ks = [c[1] for c in cells]
    m = len(ns)
    rng = random.Random(_BOOTSTRAP_SEED)
    srs = []
    for _ in range(_BOOTSTRAP_ITERS if m else 0):
        idx = rng.choices(range(m), k=m)
        srs.append(sum(ks[i] for i in idx) / sum(ns[i] for i in idx))
    srs.sort()
    clustered = ([srs[int(0.025 * len(srs))], srs[min(len(srs) - 1, int(0.975 * len(srs)))]]
                 if srs else [float("nan"), float("nan")])
    return {"wilson": list(wilson(sum(ks), sum(ns))), "clustered": clustered,
            "targets": m, "resamples": _BOOTSTRAP_ITERS}


def interval_text(lo_hi) -> str:
    """``lo-hi`` in percent, one decimal."""
    return f"{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f}"


def by_city(episodes: dict) -> dict[str, dict[str, int]]:
    """Scored episodes and successes per city, the ``map_name`` before ``_block_``."""
    out: dict[str, dict[str, int]] = {}
    for a in episodes.values():
        city = str(a.row.get("map_name") or "?").split("_block_")[0]
        cell = out.setdefault(city, {"n": 0, "SR": 0})
        cell["n"] += 1
        cell["SR"] += bool(a.metrics.get("SR"))
    return dict(sorted(out.items()))


_PASS = re.compile(r"^extension_(\d+)\.json$")


def judge_passes(workdir: Path) -> list[tuple[int, Path]]:
    """``(n, path)`` per Judge record of the attempt,
    ``flight/judge/extension_<n>.json``, by ascending ``n``."""
    found = []
    for p in (workdir / "flight" / "judge").glob("extension_*.json"):
        m = _PASS.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


def extensions_flown(passes: list[tuple[int, Path]]) -> int:
    """How many of ``passes`` asked for another pass and placed a stop to
    fly (``request_second_pass`` with a non-empty ``viewpoints_to_revisit``,
    the objects the graph placed)."""
    flown = 0
    for _, path in passes:
        try:
            decision = json.loads(path.read_text()).get("decision") or {}
        except (OSError, ValueError, AttributeError):
            continue
        flown += decision.get("terminal") == "request_second_pass" and bool(decision.get("viewpoints_to_revisit"))
    return flown


def _stratum(out: dict, key: str, a) -> None:
    cell = out.setdefault(key, {"n": 0, "SR": 0})
    cell["n"] += 1
    cell["SR"] += bool(a.metrics.get("SR"))


def judge_lines(root: Path, episodes: dict) -> tuple[dict, dict]:
    """``(extensions, tiers)``: scored episodes and successes by the
    extensions the Judge flew (:func:`extensions_flown`; ``no pass``
    without a pass on disk), and by the tier that committed (the row's ``commit_path``
    after its last ``:``)."""
    extensions: dict[str, dict[str, int]] = {}
    tiers: dict[str, dict[str, int]] = {}
    for a in episodes.values():
        passes = judge_passes(root / str(a.row.get("workdir") or ""))
        _stratum(extensions, str(extensions_flown(passes)) if passes else "no pass", a)
        _stratum(tiers, str(a.row.get("commit_path") or "none").rsplit(":", 1)[-1], a)
    ordered = dict(sorted(extensions.items(), key=lambda kv: (kv[0] == "no pass", kv[0])))
    return ordered, dict(sorted(tiers.items(), key=lambda kv: (-kv[1]["n"], kv[0])))


def strata_text(strata: dict) -> str:
    """``key: SR k/n (x%)`` per stratum."""
    return "  ".join(f"{k}: SR {pct(v['SR'], v['n'])}" for k, v in strata.items())


def perception(episodes: dict) -> dict:
    """Worker hours spent perceiving (``metrics.perception_s``: render,
    segment and fold) against the same episodes' ``wall_s``, and the mean
    ``metrics.sam_frames``, over the scored episodes whose row carries both."""
    carry = [a.metrics for a in episodes.values()
             if isinstance(a.metrics.get("perception_s"), (int, float))
             and isinstance(a.metrics.get("sam_frames"), (int, float))]
    return {"episodes": len(carry),
            "perception_h": sum(float(m["perception_s"]) for m in carry) / 3600.0,
            "worker_h": sum(float(m.get("wall_s") or 0.0) for m in carry) / 3600.0,
            "sam_frames_mean": sum(float(m["sam_frames"]) for m in carry) / len(carry) if carry else None}


def cancelled(episodes: dict) -> dict[str, int]:
    """``llm_usage.cancelled`` summed, and the episodes it touched: requests
    the method gave up on (a culled Reasoner's among them), for which the
    serve reports no tokens."""
    counts = [_counter(a, "llm_usage", "cancelled") for a in episodes.values()]
    return {"total": sum(counts), "episodes": sum(1 for c in counts if c)}


def call_modes(root: Path, episodes: dict, policy: str | None) -> dict | None:
    """A baseline's answered calls by mode, off each attempt's
    ``<policy>/calls.json`` (``baselines.seam.BaselineHarness.llm_json``);
    ``None`` for the method, which writes none."""
    if not policy or policy == "worlds":
        return None
    modes: Counter = Counter()
    landed = 0
    for a in episodes.values():
        try:
            calls = json.loads((root / str(a.row.get("workdir") or "") / policy / "calls.json").read_text())
        except (OSError, ValueError):
            continue
        landed += 1
        modes.update(str(c.get("mode")) for c in calls if isinstance(c, dict))
    return {"policy": policy, "modes": dict(sorted(modes.items())), "episodes": landed,
            "without": len(episodes) - landed}


def navigation_error(scored: dict[str, dict]) -> dict:
    """Upstream's NE (``metrics.NE``, the final pose's distance to the
    target): mean and median over the scored episodes that carry it."""
    ne = [float(m["NE"]) for m in scored.values() if isinstance(m.get("NE"), (int, float))]
    return {"mean": round(sum(ne) / len(ne), 2) if ne else None,
            "median": float(statistics.median(ne)) if ne else None, "n": len(ne)}


def report(root: Path, only: set[str] | None = None, *, allow_partial: bool = False) -> dict:
    """This run's headline numbers, every figure over ``only`` when given."""
    read = _rows.load_scored(root, only, allow_partial=allow_partial)
    episodes, stats = read.episodes, read.stats
    scored = read.metrics
    policy = (read.manifest.get("method") or {}).get("policy")
    n = len(scored)
    if n == 0:
        raise SystemExit(
            f"run_report: no scored rows under {root} "
            f"(attempt rows: {stats.rows}, no_metrics: {stats.no_metrics}, "
            f"infra: {stats.infra})"
        )
    mean_spl, spl_missing = spl(scored)
    joint = Counter((bool(m.get("OSR")), bool(m.get("SR"))) for m in scored.values())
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
        "ring_m": read.ring_m,
        # A flight row (it carries ``ended_by``) is scored on the pose flown,
        # a bench row on the replay's.
        "flown": all("ended_by" in m for m in scored.values()),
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
        "SR_ci": sr_interval(episodes),
        "by_city": by_city(episodes),
        # A baseline commits a label of its own, not a node of the graph.
        "provenance": provenance(episodes) if policy == "worlds" else {},
        **dict(zip(("judge_extensions", "commit_tiers"), judge_lines(root, episodes))),
        "NE": navigation_error(scored),
        "cost": dataclasses.asdict(cost(episodes)),
        "perception": perception(episodes),
        "cancelled": cancelled(episodes),
        "call_modes": call_modes(root, episodes, policy),
        "transport_costs": transport_costs(episodes),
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
    ring = f"{r['ring_m']:g} m" if r["ring_m"] is not None else "unrecorded"
    print(f"success: the {ring} ring on the drone's final {'flown' if r['flown'] else 'replay'} pose")
    print(f"SR = {pct(r['SR'], n)}")
    ci = r["SR_ci"]
    print(f"SR 95% CI: Wilson {interval_text(ci['wilson'])}%; target-clustered bootstrap "
          f"{interval_text(ci['clustered'])}% over {ci['targets']} targets "
          f"({ci['resamples']} resamples)")
    print("SR by city: " + "  ".join(f"{city} {pct(c['SR'], c['n'])}" for city, c in r["by_city"].items()))
    print(f"OSR = {pct(r['OSR'], n)}")
    print(f"SPL = {r['SPL']:.3f} (mean over {n}; an unsuccessful episode scores 0"
          + (f"; {r['spl_missing']} successes carry no spl_pos and score 0)"
             if r["spl_missing"] else ")"))
    if r["NE"]["n"]:
        print(f"NE (final pose to target) mean {r['NE']['mean']:.2f} m, "
              f"median {r['NE']['median']:.2f} m over {r['NE']['n']}")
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
    for line in provenance_lines(r["provenance"]):
        print(line)
    print(f"Judge extensions used: {strata_text(r['judge_extensions'])}")
    print(f"commit tier: {strata_text(r['commit_tiers'])}")
    for line in cost_lines(r["cost"]):
        print(line)
    p = r["perception"]
    print(f"perception ({p['episodes']} of {n} scored episodes carry it): " + (
        f"{p['perception_h']:,.1f} of their {p['worker_h']:,.1f} worker h "
        f"({100 * p['perception_h'] / p['worker_h']:.1f}%); SAM frames per episode mean "
        f"{p['sam_frames_mean']:,.1f}" if p["episodes"] and p["worker_h"] else "n/a"))
    print(f"cancelled requests (no usage reported for them) = {r['cancelled']['total']:,} "
          f"over {r['cancelled']['episodes']:,} episodes")
    modes = r["call_modes"]
    if modes is not None:
        total = sum(modes["modes"].values())
        print(f"call modes ({modes['policy']}/calls.json, {total:,} calls over "
              f"{modes['episodes']:,} episodes, {modes['without']:,} episodes without one): "
              + _rows.histogram_text(modes["modes"]))
    for line in transport_cost_lines(r["transport_costs"]):
        print(line)


def main(argv: list[str] | None = None) -> int:
    load_env()

    def show(reports, args, line):
        for r in reports:
            if line is not None:
                print(f"\n{line}")
            render(r)

    return _rows.reader_main(
        argv, __doc__,
        lambda args, only: [report(root, only, allow_partial=args.allow_partial) for root in args.roots],
        show, roots_help="run roots, each reported in turn",
    )

if __name__ == "__main__":
    raise SystemExit(main())
