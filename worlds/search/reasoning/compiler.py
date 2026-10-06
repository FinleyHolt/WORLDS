"""Parse-first reasoning engine with N parallel reasoners.

Each reasoner runs the three-stage Interpret-Ground-Ask loop
independently. There is no LLM critic in the loop: Stage 1 is a one-shot
structured-output call, Stage 2 iterates read-only tools until the
reasoner signals done, and deterministic validators police every
structured commit. A deterministic broken filter keeps the finished plans
whose observations reach a grounded question.

When the constructor is given a ``workdir`` (or ``SEARCH_COMPILE_WORKDIR``
is set in the environment), the compiler streams the per-turn runner IPC
artefacts (``tour.json``, ``finalized/*.json``) to disk via
:class:`CompileWorkdir` as soon as each reasoner commits.


Pipeline:

  Stage 1 (INTEL)
    Spawn N reasoners that run in parallel, each with its own
    persistent context. Every reasoner receives the intel packet
    (operator instruction + tile summary + abstract catalogue) and
    emits a rough plan + a list of visual classes for SAM to segment
    in one structured-output call. There is no critic: a deterministic
    gate validates each commit and the broken filter partitions the
    finished plans downstream.

  Stage 1.5 (cross-reasoner concept union, string-dedup only)
    Every reasoner's Stage-1 ``sam_concepts`` list is unioned across
    reasoners and collapsed by a deterministic case-fold + whitespace
    normalisation into one canonical class set. No SAM call fires and
    the world-state ObjectGraph is not mutated here. The union string
    is forwarded to the runtime so the per-frame image-mode
    ``/segment`` calls in flight know which classes to segment;
    SAM inference and ObjectGraph ingest are flight-time only,
    per tour stop.

  Stage 2 (TOOLS + TOUR PLAN)
    Each reasoner receives the tools packet (tool descriptions + a
    summary of its prior plan). It iterates ``search_features`` /
    ``get_feature_context`` over the one provenance-tagged world-state
    graph until it commits ``done_querying``,
    then commits one structured-output call against
    ``submit_tour_plan`` carrying the resolved/unresolved bindings,
    the per-reasoner question forest, and the flat observations
    list. The reasoner cannot call SAM directly; pre-flight has no
    detections (nothing is segmented before takeoff).

  Broken filter (deterministic)
    ``tour_synth.is_reasoner_plan_broken`` drops any reasoner
    whose ``tour_plan_observations`` is empty or whose observations
    reference no question-tree leaves with a non-empty
    ``referent_fid``. Alive reasoners contribute observations to the
    tour synthesizer; broken ones contribute nothing.

  Tour synth + runtime
    The deterministic tour synthesizer deduplicates alive reasoners'
    observations and orders them by shortest-Hamiltonian-path. The
    runtime pilot (examiner + per-stop reasoner round) owns target-yes
    decisions against live perception evidence.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from worlds.search.reasoning.race import wait_all_under_deadline, wait_first_m_under_deadline

from worlds.search.protocol import EvidenceItem
from worlds.llm.http import CallCancelled
from worlds.search._stage import stage as net_meter_stage
from worlds.search.llm.tools import ToolContext, get_graph_summary
from worlds.search.reasoning.workdir import (
    CompileWorkdir,
)
from worlds.search.reasoning.concept_union import ConceptUnionResult
from worlds.search.reasoning.errors import (
    CompileInfraError,
    is_cuda_oom,
    is_transient_infra,
)
from worlds.search.reasoning.reasoner_loop import (
    Stage1Output,
    run_stage1,
    run_stages_2_3,
)
from worlds.search.protocol import CompilerInput

log = logging.getLogger(__name__)


_DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8001/v1"
_DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "inkling-small")


# ---------------------------------------------------------------------------
# Tile summary (Stage 1 intel packet)
# ---------------------------------------------------------------------------


def _build_tile_summary(
    *,
    scene: list,
    grid_shape: tuple[int, int],
    inp_features: dict,
    tile_name: str | None,
    graph: object | None,
    cell_size_m: float,
) -> str:
    """Render a compact tile-structure summary for the Stage-1 packet.

    Two lines: grid shape + per-category named/total counts. The reasoner
    uses the category line to decide whether ``features:category=`` is a
    viable source for a reasoner; everything else (terrain mix,
    spatial-structure prose, crossings) was eating context for nothing.
    """
    ctx = ToolContext(
        scene=scene,
        grid_shape=grid_shape,
        features=inp_features,
        tile_name=tile_name,
        graph=graph,
        cell_size_m=cell_size_m,
    )
    summary = get_graph_summary(ctx)
    lines: list[str] = []
    lines.append(
        f"Tile: {summary['grid_size'][0]}x{summary['grid_size'][1]} cells, "
        f"{summary.get('cell_size_m', '?')}m each"
    )

    if ctx.graph is not None:
        cat_counts: dict[str, int] = {}
        named_counts: dict[str, int] = {}
        for node in ctx.graph.nodes.values():
            cls = str(getattr(node, "class_name", "") or "")
            if not cls:
                continue
            cat_counts[cls] = cat_counts.get(cls, 0) + 1
            if getattr(node, "name", None):
                named_counts[cls] = named_counts.get(cls, 0) + 1
        if cat_counts:
            ordered = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            parts = [
                f"{cat}({named_counts.get(cat, 0)} named / {total} total)"
                for cat, total in ordered
            ]
            lines.append("Categories: " + ", ".join(parts))

    return "\n".join(lines)


def _render_evidence_brief(evidence_log: list | None, max_items: int = 8) -> str:
    """Compact multi-turn intel summary for the Stage-1 packet."""
    if not evidence_log:
        return ""
    now = time.time()
    items = list(evidence_log)[-max_items:]
    out: list[str] = []
    for ev in items:
        kind = getattr(ev, "kind", "text")
        tau = getattr(ev, "reference_time", now)
        age = max(0.0, now - float(tau))
        age_label = f"{int(age)}s ago" if age < 120 else f"{int(age // 60)}m ago"
        meta = getattr(ev, "metadata", {}) or {}
        source = meta.get("source", "?")
        raw = getattr(ev, "raw", "")
        if kind == "text":
            body = str(raw).strip()
        elif isinstance(raw, dict):
            body = (
                f"detection {raw.get('label', '?')!r} "
                f"confidence={raw.get('confidence', '?')}"
            )
        else:
            body = str(raw)
        if len(body) > 240:
            body = body[:237] + "..."
        out.append(f"- [{kind}:{source} {age_label}] {body}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Concept union helpers (cross-reasoner SAM dedup)
# ---------------------------------------------------------------------------


_NULL_CONCEPT_TOKENS = frozenset({"none", "null", "n/a", "na"})


def _is_null_token(s: str) -> bool:
    return s.strip().lower() in _NULL_CONCEPT_TOKENS


def _normalize_concept_phrase(s: str) -> str:
    """Lowercase, strip, and collapse internal whitespace.

    The case-fold normalization the union builder later assumes:
    case variants of the same phrase map to one canonical form.
    Collapsing internal whitespace handles double-spaced modifiers.
    """
    return " ".join((s or "").strip().lower().split())


def _extract_reasoner_discriminators(plan: dict) -> list[tuple[str, str]]:
    """Per-reasoner discriminator specs from the Stage-1 plan.

    Reads ``discriminators`` from the Stage-1 plan. Each entry is
    ``{"phrase": <as the operator wrote it>, "kind":
    "attribute"|"spatial"|"named"}``. Returns ``(phrase, kind)``
    tuples with whitespace-normalised phrases. ``kind`` is normalised
    to lowercase; unknown kinds fall through as ``"attribute"`` (the
    most permissive choice for the citation gate, which only reads
    ``phrase``). Entries with empty or null phrases are dropped.
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for entry in plan.get("discriminators") or []:
        if isinstance(entry, dict):
            raw_phrase = entry.get("phrase")
            raw_kind = entry.get("kind") or "attribute"
        elif isinstance(entry, str):
            raw_phrase = entry
            raw_kind = "attribute"
        else:
            continue
        if not isinstance(raw_phrase, str) or _is_null_token(raw_phrase):
            continue
        phrase = " ".join(raw_phrase.split())
        if not phrase:
            continue
        kind = str(raw_kind).strip().lower()
        if kind not in ("attribute", "spatial", "named"):
            kind = "attribute"
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((phrase, kind))
    return out


_MAX_DISCRIMINATORS_UNION = 16


def _build_discriminators_union(
    parseable: list[dict],
) -> list[dict]:
    """Union per-reasoner discriminators into a single list.

    Dedup is case-insensitive on the normalised phrase. When the
    same phrase appears across reasoners with different ``kind``
    tags, keep the first occurrence's kind (downstream consumers
    only require the phrase substring; the kind is metadata for
    future gates).
    """
    out: list[dict] = []
    seen: set[str] = set()
    for h in parseable:
        plan = h.get("parse_tree") or {}
        for phrase, kind in _extract_reasoner_discriminators(plan):
            key = phrase.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append({"phrase": phrase, "kind": kind})
            if len(out) >= _MAX_DISCRIMINATORS_UNION:
                return out
    return out


def _extract_reasoner_concepts(plan: dict) -> list[tuple[str, str]]:
    """Role-tagged SAM concept specs for one reasoner.

    Reads ``sam_concepts`` from the Stage-1 plan. Each entry is
    ``{"class": <phrase>, "role": "target"|"anchor"}``.
    Returns a list of ``(class_phrase, role)`` tuples. The class phrase is
    case-folded + whitespace-collapsed before being fed to SAM.

    Also accepts a bare ``list[str]`` shape (each string treated as
    ``role="target"``) so plans and on-disk workdir artefacts that carry
    only class phrases still load. Empty strings and placeholder
    tokens ``"none"`` / ``"null"`` / ``"n/a"`` are dropped. Entries
    are deduplicated by ``(class, role)``; first-occurrence order is
    preserved.
    """
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in plan.get("sam_concepts") or []:
        if isinstance(entry, dict):
            raw_class = entry.get("class")
            raw_role = entry.get("role") or "target"
        elif isinstance(entry, str):
            raw_class = entry
            raw_role = "target"
        else:
            continue
        if not isinstance(raw_class, str) or _is_null_token(raw_class):
            continue
        s = _normalize_concept_phrase(raw_class)
        if not s:
            continue
        role = str(raw_role).strip().lower()
        if role not in ("target", "anchor"):
            role = "target"
        key = (s, role)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


# ---------------------------------------------------------------------------
# Render-spec → reasoner result
# ---------------------------------------------------------------------------


def _stage1_to_parse_tree_stub(stage1_plan: dict) -> dict:
    """Adapt a Stage-1 plan into a parse_tree-shaped dict.

    Downstream consumers (CityNav runner's TargetSpec build, the
    benchmark adapter) read parse_tree.target_noun / sam_concepts. The
    stub keeps that surface alive without dragging in the deleted
    parser schema.
    """
    target = stage1_plan.get("target_noun") or ""
    return {
        "target_noun": target,
        "target_habitat": stage1_plan.get("target_habitat") or "",
        "target_clause_id": "target",
        "clauses": [
            {
                "id": "target",
                "raw": target,
                "role": "target",
                "anchor": target,
                "anchor_kind": "common",
                "spatial_intent": stage1_plan.get("rough_plan") or "",
                "budget_hint": 0,
                "sam_concept": "",
            }
        ],
        "sam_concepts": list(stage1_plan.get("sam_concepts") or []),
    }


def _finalize_reasoner(
    reasoner_id: int,
    stage1_plan: dict,
    transcript: list[dict],
    *,
    t_start: float,
    parse_ms: float,
    seed: int | None,
) -> dict:
    """Assemble the per-reasoner finalized dict consumed by the
    broken filter, tour synth, and runtime."""
    parse_tree_view = _stage1_to_parse_tree_stub(stage1_plan)
    return {
        "reasoner_id": reasoner_id,
        "seed": seed,
        "parse_tree": parse_tree_view,
        "program": {"layers": []},
        "receipt": {
            "target_noun": stage1_plan.get("target_noun") or "",
            "target_habitat": stage1_plan.get("target_habitat") or "",
            "clauses": [],
            "unresolved_clauses": [],
        },
        "summary": stage1_plan.get("rough_plan") or "",
        "unresolved_clauses": [],
        "transcript": transcript,
        "error": None,
        "timing_ms": {
            "parse": parse_ms,
            "total": round((time.monotonic() - t_start) * 1000, 1),
        },
        "elapsed_s": round(time.monotonic() - t_start, 3),
    }


# ---------------------------------------------------------------------------
# Empty-result helpers
# ---------------------------------------------------------------------------


def _build_instruction(mission: dict | None) -> str:
    if mission is None:
        return ""
    return str(mission.get("instruction") or mission.get("goal") or "").strip()


def _resolve_vllm(model: str | None) -> tuple[str, str, str]:
    """Resolve (model, base_url, api_key) from env defaults if not supplied."""
    base_url = os.environ.get("LLM_BASE_URL", _DEFAULT_VLLM_BASE_URL)
    api_key = os.environ.get("LLM_API_KEY", "EMPTY")
    resolved_model = model or _DEFAULT_LLM_MODEL
    return resolved_model, base_url, api_key


def _raise_if_every_reasoner_lost_the_serve(
    faults: dict[int, BaseException], launched: list[int], stage: str
) -> None:
    """Raise ``CompileInfraError(serve_unreachable)`` when every Reasoner
    launched into ``stage`` failed on the transport, after the transport's
    own retries. A compile with even one Reasoner that failed on its own
    output (or was culled) stays a scored outcome."""
    if launched and all(rid in faults for rid in launched):
        first = faults[min(launched)]
        raise CompileInfraError(
            f"all {len(launched)} Reasoners launched into {stage} lost the serve: "
            f"{type(first).__name__}: {first}",
            cause_tag="serve_unreachable",
        ) from first


def _empty_result(
    grid_shape: tuple[int, int],
    error: str,
    *,
    error_kind: str | None = None,
    reason: str | None = None,
) -> dict:
    """Return a minimal result dict when no reasoner produced a tour.

    ``error_kind`` is a stable machine-readable tag (e.g.
    ``"no_instruction"``, ``"no_resolvable_observation"``) downstream
    consumers (the episode row, the runtime gate) can branch on
    without parsing ``error``'s free text. ``reason`` is an optional
    short structured tail (e.g. ``"5/5 reasoners broken"``) that
    augments the warn log.
    """
    del grid_shape
    if reason:
        log.warning(
            "compile aborted [%s]: %s (%s)", error_kind or "unspecified", error, reason
        )
    else:
        log.warning("compile aborted [%s]: %s", error_kind or "unspecified", error)
    return {
        "reasoners": [],
        "ensemble": {
            "n_reasoners": 0,
            "alive_rids": [],
            "broken_rids": [],
        },
        "alive_rids": [],
        "broken_rids": [],
        "program": None,
        "receipt": None,
        "resolver_evidence": [],
        "unresolved_anchors": [],
        "warnings": [error],
        "error": error,
        "error_kind": error_kind,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------


class WorldsCompiler:
    """Parse-first compiler with N parallel reasoners + broken filter.

    Each call to :meth:`compile` runs N reasoners in parallel through two
    staged prompt packets (Stage 1 intel and Stage 2 tools + tour
    plan), string-dedups the union of their visual concepts (no
    pre-flight SAM call, no ObjectGraph mutation; SAM segmentation and
    ingest are flight-time, per tour stop), then drops broken
    reasoners via :func:`tour_synth.is_reasoner_plan_broken`. Alive
    reasoners' observations feed the deterministic tour synthesizer.
    ``n_reasoners`` is the test-time-compute knob (default 5).
    """

    def __init__(
        self,
        model: str | None = None,
        vllm_url: str | None = None,
        api_key: str | None = None,
        n_reasoners: int | None = None,
        workdir: Path | None = None,
        n_launch: int | None = None,
        stage1_deadline_s: float | None = None,
        stage123_deadline_s: float | None = None,
        stage2_keep_m: int | None = None,
        sensor_description: str = "",
    ) -> None:
        self.model, resolved_url, resolved_key = _resolve_vllm(model)
        self.vllm_url = vllm_url or resolved_url
        # api_key defaults to None (not the "EMPTY" sentinel) so an unset arg
        # falls back to the LLM_API_KEY resolved from the environment instead of
        # masking it with a truthy placeholder.
        self.api_key = api_key or resolved_key
        self.n_reasoners = n_reasoners or int(os.environ.get("REASONER_COUNT", "5"))
        # Each stage launches ``n_launch`` reasoner workers and waits for
        # every one to finish or for the hard ``deadline_s`` ceiling to
        # fire. Stragglers past the deadline get their HTTP stream torn
        # down by the cancel-event watchdog.
        env_launch = os.environ.get("SEARCH_N_LAUNCH")
        env_stage1_deadline = os.environ.get("SEARCH_STAGE1_DEADLINE_S")
        env_stage123_deadline = os.environ.get("SEARCH_STAGE123_DEADLINE_S")
        env_stage2_keep_m = os.environ.get("SEARCH_STAGE2_KEEP_M")
        self.n_launch = int(
            n_launch
            if n_launch is not None
            else (env_launch if env_launch is not None else self.n_reasoners)
        )
        if self.n_launch < 1:
            self.n_launch = 1
        self.stage1_deadline_s = float(
            stage1_deadline_s
            if stage1_deadline_s is not None
            else (env_stage1_deadline if env_stage1_deadline is not None else 120.0)
        )
        self.stage123_deadline_s = float(
            stage123_deadline_s
            if stage123_deadline_s is not None
            else (env_stage123_deadline if env_stage123_deadline is not None else 900.0)
        )
        # Short-m@k cull at the Stage 2 commitment boundary (arXiv 2505.17813).
        # When set, ``_race_stages_2_3`` returns as soon as ``stage2_keep_m``
        # reasoners commit a non-broken tour plan; the remaining slots get
        # their HTTP stream torn down. ``None`` keeps the baseline wait-all
        # behaviour. Empty / non-integer env values fall through to ``None``.
        keep_m_raw = stage2_keep_m if stage2_keep_m is not None else env_stage2_keep_m
        self.stage2_keep_m: int | None
        if keep_m_raw is None or (
            isinstance(keep_m_raw, str) and not keep_m_raw.strip()
        ):
            self.stage2_keep_m = None
        else:
            try:
                self.stage2_keep_m = int(keep_m_raw)
            except (TypeError, ValueError):
                self.stage2_keep_m = None
        self.sensor_description = sensor_description or ""
        if workdir is None:
            env_workdir = os.environ.get("SEARCH_COMPILE_WORKDIR", "").strip()
            workdir = Path(env_workdir) if env_workdir else None
        self.workdir: Path | None = workdir
        self._last_stage123_race: dict | None = None
        self._last_stage1_race: dict | None = None
        # Short-m@k summary, populated only when ``stage2_keep_m`` is set.
        # Shape mirrors ``stage123_race`` plus a ``keep_m`` field; lands in
        # the returned ``timing_detail`` under ``stage2_first_m``.
        self._last_stage2_first_m: dict | None = None

    # ------------------------------------------------------------------
    # Stage 1: N reasoners in parallel through the intel packet
    # ------------------------------------------------------------------

    def _run_stage1_parallel(
        self,
        *,
        instruction: str,
        tile_summary: str,
        evidence_brief: str,
        n: int,
        seed_base: int,
    ) -> tuple[dict[int, Stage1Output], list[dict], dict[int, BaseException]]:
        """Run N Stage-1 reasoners in parallel.

        Returns ``(stage1_outputs_by_rid, reasoners_meta, infra_faults)``
        where ``reasoners_meta`` is a list of dicts carrying ``parse_tree``
        and ``parse_ms`` per reasoner so downstream code reads those fields
        uniformly, and ``infra_faults`` maps each reasoner whose call failed
        on the transport to that exception.
        """
        outputs: dict[int, Stage1Output] = {}
        meta: list[dict] = [None] * n  # type: ignore[list-item]
        infra_faults: dict[int, BaseException] = {}

        def _run_one(
            i: int, cancel_event: threading.Event
        ) -> tuple[int, Stage1Output | None, dict]:
            t0 = time.monotonic()
            seed = (seed_base + i) & 0x7FFFFFFF
            try:
                with net_meter_stage(f"stage1_intel_h{i}", reasoner_idx=i):
                    stage1 = run_stage1(
                        instruction=instruction,
                        tile_summary=tile_summary,
                        vllm_url=self.vllm_url,
                        reasoner_model=self.model,
                        api_key=self.api_key,
                        seed=seed,
                        reasoner_index=i,
                        evidence_brief=evidence_brief,
                        sensor_description=self.sensor_description,
                        cancel_event=cancel_event,
                    )
            except Exception as e:
                log.warning("reasoner %d stage 1 failed: %s", i, e)
                if is_transient_infra(e):
                    infra_faults[i] = e
                return (
                    i,
                    None,
                    {
                        "reasoner_id": i,
                        "seed": seed,
                        "parse_tree": None,
                        "error": f"stage1: {e}",
                        "parse_ms": round((time.monotonic() - t0) * 1000, 1),
                    },
                )
            stub = _stage1_to_parse_tree_stub(stage1.plan)
            log.info(
                "reasoner %d stage1: target_noun=%r habitat=%r sam_concepts=%d (%.0fms)",
                i,
                stub.get("target_noun", "?"),
                (stub.get("target_habitat") or "")[:80],
                len(stub.get("sam_concepts", [])),
                (time.monotonic() - t0) * 1000,
            )
            return (
                i,
                stage1,
                {
                    "reasoner_id": i,
                    "seed": seed,
                    "parse_tree": stub,
                    "error": None,
                    "parse_ms": round((time.monotonic() - t0) * 1000, 1),
                },
            )

        def _on_stage1_cancel(idx: int, reason: str) -> tuple[int, None, dict]:
            seed = (seed_base + idx) & 0x7FFFFFFF
            return (
                idx,
                None,
                {
                    "reasoner_id": idx,
                    "seed": seed,
                    "parse_tree": None,
                    "error": reason,
                    "parse_ms": 0.0,
                },
            )

        def _on_stage1_worker_error(
            idx: int, exc: BaseException
        ) -> tuple[int, None, dict]:
            log.exception("reasoner %d stage 1 worker raised", idx)
            seed = (seed_base + idx) & 0x7FFFFFFF
            return (
                idx,
                None,
                {
                    "reasoner_id": idx,
                    "seed": seed,
                    "parse_tree": None,
                    "error": f"stage1_worker: {exc}",
                    "parse_ms": 0.0,
                },
            )

        race_results, race_summary = wait_all_under_deadline(
            label="stage1",
            items=list(range(n)),
            run_one=_run_one,
            on_cancel=_on_stage1_cancel,
            on_worker_error=_on_stage1_worker_error,
            is_valid=lambda r: r[1] is not None,
            deadline_s=self.stage1_deadline_s,
        )
        for idx in range(n):
            i, stage1, h = race_results[idx]
            meta[i] = h
            if stage1 is not None:
                outputs[i] = stage1
        self._last_stage1_race = race_summary
        return outputs, meta, infra_faults

    # ------------------------------------------------------------------
    # Stage 2 + 3: parallel tools + renderer per reasoner
    # ------------------------------------------------------------------

    def _race_stages_2_3(
        self,
        *,
        parseable: list[dict],
        run_one,
        on_cancel,
    ) -> list[dict]:
        """Run every Stage 2/3 reasoner to completion under the hard deadline.

        Worker shape: ``run_one(h) -> finalized_dict`` with ``reasoner_id``
        and ``dropped`` / ``valid`` fields. Workers still running when the
        deadline fires get their HTTP stream torn down via ``cancel_event``.
        """
        n_launch = len(parseable)
        if n_launch == 0:
            self._last_stage123_race = {
                "label": "stage2_3",
                "n_launch": 0,
                "deadline_s": float(self.stage123_deadline_s),
                "harvested_indices": [],
                "cancelled_indices": [],
                "reason": "empty",
            }
            return []

        def _on_worker_error(h: dict, exc: BaseException) -> dict:
            rid = int(h["reasoner_id"])
            log.exception("reasoner %d Stage 2/3 worker raised", rid)
            return {
                "reasoner_id": rid,
                "seed": h.get("seed"),
                "program": None,
                "receipt": None,
                "summary": "",
                "error": f"stage2_3_worker: {exc}",
                "_stage23_ms": 0.0,
            }

        def _is_valid(result: dict) -> bool:
            # A result is structurally valid for the race-harvest path iff
            # it did not raise and was not dropped. The broken filter
            # downstream owns the alive/broken partition.
            return not result.get("dropped") and not result.get("error")

        def _is_alive_finalized(result: dict) -> bool:
            # Short-m@k validity: ``keep_m`` retained reasoners must
            # produce real tour observations, not just structurally-valid
            # dicts. Mirrors ``_phase_broken_filter``.
            if not result or result.get("dropped") or result.get("error"):
                return False
            from worlds.search.reasoning.receipt_to_plan import (
                plans_from_tour_plans,
            )
            from worlds.search.reasoning.tour_synth import (
                is_reasoner_plan_broken,
            )

            try:
                plans = plans_from_tour_plans(finalized=[result])
            except Exception:  # never block the race on a malformed plan
                return False
            if not plans:
                return False
            return not is_reasoner_plan_broken(plans[0])

        if self.stage2_keep_m is not None:
            results_by_idx, race_summary = wait_first_m_under_deadline(
                label="stage2_3",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_alive_finalized,
                deadline_s=self.stage123_deadline_s,
                keep_m=int(self.stage2_keep_m),
            )
        else:
            results_by_idx, race_summary = wait_all_under_deadline(
                label="stage2_3",
                items=list(parseable),
                run_one=run_one,
                on_cancel=lambda h, reason: on_cancel(h, reason),
                on_worker_error=_on_worker_error,
                is_valid=_is_valid,
                deadline_s=self.stage123_deadline_s,
            )
        # Preserve original parseable order so downstream HID-indexed lookups
        # (timing arrays, the broken filter) don't shift.
        ordered = [results_by_idx[i] for i in range(n_launch)]
        # Race summary keyed by parseable index; rewrite under reasoner_id
        # so downstream consumers don't need to know about the indirection.
        race_summary["harvested_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("harvested_indices", [])
        ]
        race_summary["cancelled_reasoners"] = [
            int(parseable[i]["reasoner_id"])
            for i in race_summary.get("cancelled_indices", [])
        ]
        self._last_stage123_race = race_summary
        if self.stage2_keep_m is not None:
            self._last_stage2_first_m = dict(race_summary)
        else:
            self._last_stage2_first_m = None
        return ordered

    def _build_cancelled_finalized(
        self,
        h: dict,
        *,
        reason: str,
        grid_shape: tuple[int, int],
    ) -> dict:
        """Finalized record for a reasoner cancelled by the deadline.

        Mirrors the drop shape produced by ``reasoner_loop`` when a
        worker raises ``ReasonerDropped``: ``dropped=True``, no
        ``tour_plan_observations``. The broken filter drops these
        records because they reach no question-tree leaves.
        """
        del grid_shape
        rid = int(h["reasoner_id"])
        return {
            "reasoner_id": rid,
            "seed": h.get("seed"),
            "dropped": True,
            "dropped_reason": reason,
            "error": f"dropped: {reason}",
            "program": None,
            "receipt": None,
            "summary": "",
            "transcript": [],
            "stage2_receipt": None,
            "_stage23_ms": 0.0,
        }

    def _run_stages_2_3_parallel(
        self,
        *,
        stage1_outputs: dict[int, Stage1Output],
        ctxs_by_rid: dict[int, ToolContext],
        parseable: list[dict],
        grid_shape: tuple[int, int],
        parse_phase_t0: float,
        workdir: CompileWorkdir | None = None,
        sam_concept_union: list[str] | None = None,
        delta_intel: str | None = None,
        infra_faults: dict[int, BaseException],
    ) -> list[dict]:
        """Run stages 2 + 3 in parallel for each reasoner.

        ``delta_intel`` (a follow-on operator report) is forwarded to
        every worker's :func:`run_stages_2_3`; when set, each persistent
        reasoner continues its prior-turn conversation with the new intel
        before re-committing a tour plan. Each reasoner that fails on the
        transport (raising, or dropped after its own retries) lands in
        ``infra_faults`` under its id.
        """
        if not parseable:
            return []

        def _greedy_persist(finalized: dict) -> None:
            """Write per-reasoner finalized record as soon as the worker
            finishes, so the tour build can pick up this reasoner's
            observations before the broken filter runs.
            """
            if workdir is None or not workdir.is_active:
                return
            try:
                workdir.write_one_finalized(finalized)
            except Exception:
                log.exception(
                    "greedy checkpoint write failed for reasoner %d",
                    int(finalized.get("reasoner_id", -1)),
                )

        def _run_one(h: dict, cancel_event: threading.Event) -> dict:
            rid = h["reasoner_id"]
            stage1 = stage1_outputs.get(rid)
            if stage1 is None:
                return {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": "",
                    "error": "stage1 missing",
                    "_stage23_ms": 0.0,
                }
            ctx = ctxs_by_rid[rid]
            stage23_t0 = time.monotonic()
            try:
                with net_meter_stage(f"stage2_3_h{rid}", reasoner_idx=rid):
                    stages_out = run_stages_2_3(
                        stage1,
                        ctx=ctx,
                        reasoner_id=rid,
                        cancel_event=cancel_event,
                        sam_concept_union=list(sam_concept_union or []),
                        delta_intel=delta_intel,
                    )
            except CallCancelled:
                # Short-m@k cull: ``wait_first_m_under_deadline`` reached
                # ``keep_m`` non-broken tour plans (or hit the stage
                # deadline) and tore down this worker's in-flight LLM
                # stream. This is the designed outcome of short-m@k, not
                # a crash. Log at INFO with no traceback and label the
                # result ``cancelled`` so the accounting can distinguish
                # it from a content-broken reasoner. The dict shape
                # (program/receipt None, no tour_plan_observations)
                # still routes it out of the alive set via the broken
                # filter exactly as before.
                stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
                log.info(
                    "reasoner %d stages 2/3 cancelled by short-m@k cull "
                    "(keep_m reached or stage deadline); expected, not an error",
                    rid,
                )
                culled = {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": stage1.plan.get("rough_plan") or "",
                    "error": None,
                    "cancelled": True,
                    "cull_reason": "stage2_3_cancelled",
                    "_stage23_ms": stage23_ms,
                }
                _greedy_persist(culled)
                return culled
            except Exception as e:
                stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
                log.exception(
                    "reasoner %d stages 2/3 raised %s; marking unresolved",
                    rid,
                    type(e).__name__,
                )
                if is_transient_infra(e):
                    infra_faults[rid] = e
                failed = {
                    "reasoner_id": rid,
                    "seed": h.get("seed"),
                    "program": None,
                    "receipt": None,
                    "summary": stage1.plan.get("rough_plan") or "",
                    "error": f"stages_2_3: {e}",
                    "_stage23_ms": stage23_ms,
                }
                _greedy_persist(failed)
                return failed
            stage23_ms = (time.monotonic() - stage23_t0) * 1000.0
            if stages_out.get("infra_fault") is not None:
                infra_faults[rid] = stages_out["infra_fault"]
            finalized = _finalize_reasoner(
                rid,
                stage1.plan,
                stages_out["transcript"],
                t_start=parse_phase_t0,
                parse_ms=h["parse_ms"],
                seed=h.get("seed"),
            )
            finalized["_stage23_ms"] = stage23_ms
            finalized["stage2_receipt"] = stages_out.get("stage2_receipt")
            # ``submit_tour_plan`` carries the per-reasoner observation
            # flat list. The tour synthesizer reads these via
            # ``plans_from_tour_plans``; the broken filter drops any
            # reasoner whose observations reach no grounded leaf.
            tour_observations = stages_out.get("tour_plan_observations")
            if isinstance(tour_observations, list):
                finalized["tour_plan_observations"] = tour_observations
            # Per-reasoner Question forest from the tour plan (leaves
            # + compositions; ids prefixed with the reasoner tag). The
            # per-stop reasoner Reasoner scores any node it wants;
            # the end-of-tour reasoner reads the rolled-up scores.
            tour_questions = stages_out.get("questions")
            if isinstance(tour_questions, list):
                finalized["questions"] = list(tour_questions)
            # Stash the live Reasoner so the engine can drive per-stop
            # rounds against the same conversation post-compile. The
            # underscore prefix tells the workdir writer to drop it
            # from ``finalized/r*.json``; the reasoner is a live object,
            # not JSON-serialisable. The engine reads this in
            # ``SearchLoop.update_compile`` after ``compile()`` returns.
            persistent_reasoner = stages_out.get("reasoner")
            if persistent_reasoner is not None:
                finalized["_persistent_reasoner"] = persistent_reasoner
                # Stash the Stage-1 plan beside the live reasoner so a
                # follow-on (delta) turn can reconstruct a Stage1Output
                # wrapping the same reasoner without re-running Stage 1.
                # Underscore-prefixed so the workdir writer drops it.
                finalized["_stage1_plan"] = dict(stage1.plan or {})
            if stages_out.get("dropped"):
                finalized["dropped"] = True
                finalized["dropped_reason"] = stages_out.get("dropped_reason")
                if not finalized.get("error"):
                    finalized["error"] = f"dropped: {stages_out.get('dropped_reason')}"
            _greedy_persist(finalized)
            return finalized

        def _on_cancel(h: dict, reason: str) -> dict:
            cancelled = self._build_cancelled_finalized(
                h, reason=reason, grid_shape=grid_shape
            )
            _greedy_persist(cancelled)
            return cancelled

        return self._race_stages_2_3(
            parseable=parseable, run_one=_run_one, on_cancel=_on_cancel
        )

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    def compile(
        self,
        inp: CompilerInput,
        *,
        reuse_reasoners: dict[int, Any] | None = None,
        reuse_plans: dict[int, dict] | None = None,
        delta_intel: str | None = None,
        synthesize: bool = True,
    ) -> dict:
        """Run one compile turn.

        ``reuse_reasoners`` + ``delta_intel`` drive a follow-on (delta) turn:
        instead of spawning fresh Stage-1 reasoners, the live persistent
        reasoners are wrapped as ``Stage1Output`` (Stage 1 LLM skipped) and
        ``delta_intel`` is fed into each reasoner's Stage-2 continuation so it
        updates its belief and re-commits a tour plan. The cheap concept
        union, ctx build, broken filter, and tour synthesis all run
        unchanged. Single-turn calls leave all three None.

        ``synthesize=False`` returns after the broken filter without
        re-synthesizing a whole tour or writing ``tour.json``: the result
        still carries the re-armed reasoners, ensemble, and per-reasoner
        observations. Used by a mid-flight follow-on, where the runner
        extends the live tour from the updated observations (preserving the
        flown prefix) rather than replacing it.
        """
        scene = list(inp.scene or [])
        gs = inp.grid_shape
        grid_shape: tuple[int, int] = (int(gs[0]), int(gs[1]))
        instruction = _build_instruction(inp.mission)
        if not instruction:
            return _empty_result(
                grid_shape,
                "no instruction in mission",
                error_kind="no_instruction",
            )

        t0 = time.monotonic()
        compile_started_at = time.time()
        tile_origin_xy = inp.tile_origin_xy or (0.0, 0.0)
        cell_size_m = inp.cell_size_m if inp.cell_size_m is not None else 5.0

        # The Find/Inspect memo lives for this one pass: a pass reads one
        # graph state from one pose, and nothing the memo holds reaches a
        # later compile or a later episode this worker flies.
        # ``SEARCH_COMPILE_CACHE=0`` disables it for A/B latency measurement.
        # The counters dict is shared with every ``ToolContext`` built below
        # so ``dispatch_tool`` increments land here.
        cache_enabled = os.environ.get("SEARCH_COMPILE_CACHE", "1") != "0"
        tool_result_cache: dict | None = {} if cache_enabled else None
        tool_cache_counters: dict | None = (
            {"hits": 0, "misses": 0} if cache_enabled else None
        )

        self._last_stage123_race = None
        self._last_stage1_race = None
        self._last_stage2_first_m = None
        env_seed_base = os.environ.get("SEARCH_SEED_BASE")
        if env_seed_base is not None:
            seed_base = int(env_seed_base) & 0xFFFFFFFF
        else:
            seed_base = time.time_ns() & 0xFFFFFFFF
        # ``n`` is the launch count (fresh-context reasoners spawned in
        # Stage 1). Stage 1 and Stage 2/3 each run their own tail-statistic
        # race over those workers; the cutoffs are set independently per
        # stage because Stage 2/3 has much higher per-reasoner variance
        # than Stage 1.
        n = max(1, int(self.n_launch))

        workdir = CompileWorkdir(self.workdir, int(inp.step_idx))
        # Per-phase timing, accumulated as each phase finishes and returned
        # under ``result["timing_detail"]``.
        timing_detail: dict[str, dict] = {}

        log.info(
            "Generating %d reasoners on instruction %r (model=%s); "
            "stage1 deadline=%.0fs, stage123 deadline=%.0fs",
            n,
            instruction[:80],
            self.model,
            float(self.stage1_deadline_s),
            float(self.stage123_deadline_s),
        )

        evidence_log = list(inp.evidence_log or [])
        evidence_brief = _render_evidence_brief(evidence_log)
        if evidence_log:
            log.info(
                "Multi-turn context: %d prior evidence items folded into intel packet",
                len(evidence_log),
            )

        # ---- Phase: Stage 1 ----
        parse_phase_t0 = time.monotonic()
        if reuse_reasoners:
            # Follow-on (delta) turn: skip the Stage-1 LLM and wrap the
            # live persistent reasoners (each carrying its prior-turn
            # transcript) as Stage1Output so Stage 2/3 continues the same
            # conversation under the new intel. ``reuse_plans`` carries
            # each reasoner's prior Stage-1 plan (target_noun, anchors,
            # sam_concepts) so the concept union + prebake snap are stable.
            reasoners = []
            stage1_outputs: dict[int, Stage1Output] = {}
            stage1_plans = {}
            for rid, reasoner in reuse_reasoners.items():
                plan = dict((reuse_plans or {}).get(rid) or {})
                stage1_outputs[rid] = Stage1Output(
                    plan=plan,
                    reasoner=reasoner,
                    instruction=instruction,
                    transcript=[],
                )
                stage1_plans[rid] = plan
                reasoners.append(
                    {
                        "reasoner_id": rid,
                        "seed": None,
                        "parse_tree": _stage1_to_parse_tree_stub(plan),
                        "error": None,
                        "parse_ms": 0.0,
                    }
                )
            log.info(
                "Follow-on turn: reusing %d persistent reasoner(s) %s (Stage 1 "
                "skipped)",
                len(stage1_outputs),
                sorted(stage1_outputs.keys()),
            )
        else:
            tile_summary = _build_tile_summary(
                scene=scene,
                grid_shape=grid_shape,
                inp_features=inp.features or {},
                tile_name=inp.tile_name,
                graph=inp.graph,
                cell_size_m=cell_size_m,
            )
            stage1_outputs, reasoners, stage1_faults = self._run_stage1_parallel(
                instruction=instruction,
                tile_summary=tile_summary,
                evidence_brief=evidence_brief,
                n=n,
                seed_base=seed_base,
            )
            stage1_plans = {rid: s.plan for rid, s in stage1_outputs.items()}
        parse_phase_ms = (time.monotonic() - parse_phase_t0) * 1000
        parseable = [h for h in reasoners if h.get("parse_tree")]
        log.info(
            "Stage 1: %d/%d reasoners produced a plan in %.0fms",
            len(parseable),
            n,
            parse_phase_ms,
        )
        timing_detail["stage1"] = {
            "wall_ms": round(parse_phase_ms, 1),
            "per_reasoner_ms": [
                round(float(h.get("parse_ms") or 0.0), 1) for h in reasoners
            ],
        }
        if self._last_stage1_race is not None:
            timing_detail["stage1_race"] = dict(self._last_stage1_race)
        if not parseable:
            if not reuse_reasoners:
                _raise_if_every_reasoner_lost_the_serve(
                    stage1_faults, list(range(n)), "Stage 1"
                )
            errs = [h.get("error") for h in reasoners if h.get("error")]
            return _empty_result(
                grid_shape,
                f"all {n} stage1 calls failed: {errs[:3]}",
                error_kind="stage1_all_failed",
                reason=f"{n}/{n} stage1 workers errored",
            )

        # ---- Phase: Stage 1.5: concept union (string-dedup only; no
        # pre-flight SAM segment) ----
        sam_phase_t0 = time.monotonic()
        union_stats: dict[str, float] = {}
        union_result = self._phase_concept_union(
            parseable=parseable,
            stats_out=union_stats,
        )
        union_concepts = list(union_result.union)
        timing_detail["concept_union"] = {
            "wall_ms": round(float(union_stats.get("concept_union_ms", 0.0)), 1),
        }

        # One ToolContext per reasoner over the one shared world-state graph.
        ctxs_by_rid: dict[int, ToolContext] = {}
        for h in parseable:
            ctxs_by_rid[h["reasoner_id"]] = ToolContext(
                scene=scene,
                grid_shape=grid_shape,
                features=inp.features or {},
                tile_name=inp.tile_name,
                graph=inp.graph,
                robot_pose=inp.robot_pose,
                tile_origin_xy=tile_origin_xy,
                cell_size_m=cell_size_m,
                tool_result_cache=tool_result_cache,
                tool_cache_counters=tool_cache_counters,
            )
        sam_phase_ms = (time.monotonic() - sam_phase_t0) * 1000
        log.info(
            "SAM phase: %d reasoners prepped in %.0fms",
            len(parseable),
            sam_phase_ms,
        )

        # ---- Phase: Stage 2 (LLM tools + tour plan) ----
        resolve_phase_t0 = time.monotonic()
        stage23_ms_by_rid: dict[int, float] = {}
        stage23_faults: dict[int, BaseException] = {}
        finalized = self._run_stages_2_3_parallel(
            stage1_outputs=stage1_outputs,
            ctxs_by_rid=ctxs_by_rid,
            parseable=parseable,
            grid_shape=grid_shape,
            parse_phase_t0=parse_phase_t0,
            sam_concept_union=list(union_concepts),
            workdir=workdir,
            delta_intel=delta_intel,
            infra_faults=stage23_faults,
        )
        _raise_if_every_reasoner_lost_the_serve(
            stage23_faults, [int(h["reasoner_id"]) for h in parseable], "Stage 2"
        )
        # Drain profile-only fields. Per-reasoner finalized
        # artefacts were already written greedily inside the
        # thread pool (they filter underscore-prefixed keys), so
        # there's no batch write here on the fresh-compile path.
        stage23_ms_by_rid = {
            int(f["reasoner_id"]): float(f.pop("_stage23_ms", 0.0))
            for f in finalized
        }
        resolve_phase_ms = (time.monotonic() - resolve_phase_t0) * 1000
        log.info(
            "Stage 2: %d reasoners in %.0fms",
            len(parseable),
            resolve_phase_ms,
        )
        # Greedy stage2_3 snapshot in HID order (zeros for resume paths).
        _s23_per_hyp = [
            round(stage23_ms_by_rid.get(int(h["reasoner_id"]), 0.0), 1)
            for h in reasoners
        ]
        timing_detail["stage2_3"] = {
            "wall_ms": round(sum(_s23_per_hyp), 1),
            "per_reasoner_ms": _s23_per_hyp,
        }
        if self._last_stage123_race is not None:
            timing_detail["stage123_race"] = dict(self._last_stage123_race)
        if self._last_stage2_first_m is not None:
            timing_detail["stage2_first_m"] = dict(self._last_stage2_first_m)

        # Reasoners cancelled by the short-m@k cull finish Stage 2 with no
        # tour observations; their full finalized record (cancelled=True,
        # cull_reason) is written greedily to disk but is not in the
        # returned in-memory ``finalized`` list. Recover the cull set from
        # the race summary so the backfilled stub carries the flag and the
        # broken-vs-culled accounting below distinguishes a deliberate cull
        # from a genuinely broken plan.
        _race_summary = self._last_stage2_first_m or self._last_stage123_race or {}
        _culled_set = {
            int(r)
            for r in (
                _race_summary.get("cancelled_reasoners")
                or _race_summary.get("cancelled_indices")
                or []
            )
        }
        for h in reasoners:
            if h.get("parse_tree"):
                continue
            if any(
                int(f["reasoner_id"]) == int(h["reasoner_id"]) for f in finalized
            ):
                continue
            stub = {
                "reasoner_id": h["reasoner_id"],
                "seed": h.get("seed"),
                "program": None,
                "receipt": None,
                "error": h.get("error"),
            }
            if int(h["reasoner_id"]) in _culled_set:
                stub["cancelled"] = True
                stub["cull_reason"] = "stage2_3_cancelled"
            finalized.append(stub)
        finalized.sort(key=lambda x: x["reasoner_id"])

        # ---- Phase: Broken filter (deterministic) ----
        filter_t0 = time.monotonic()
        partition = self._phase_broken_filter(finalized=finalized)
        filter_ms = (time.monotonic() - filter_t0) * 1000
        timing_detail["broken_filter"] = {"wall_ms": round(filter_ms, 1)}

        alive_rids = [int(h) for h in (partition.get("alive_rids") or [])]
        broken_rids_set: set[int] = {
            int(h) for h in (partition.get("broken_rids") or [])
        }
        # Short-m@k culls land in broken_rids_set (their cancelled record
        # carries no observations), but they are a deliberate cancellation,
        # not a genuinely broken plan. Recover them from the race summary
        # (authoritative) rather than the per-record flag, which the
        # in-memory finalized list does not reliably carry.
        culled_rids = sorted(_culled_set & broken_rids_set)
        genuine_broken = len(broken_rids_set) - len(culled_rids)
        log.info(
            "Reasoners finalized: %d alive / %d broken / %d culled (short-m@k): %s / %d total",
            len(alive_rids),
            genuine_broken,
            len(culled_rids),
            culled_rids,
            n,
        )

        # Best reasoner = lowest reasoner_id among alive (deterministic
        # tie-break). When alive is empty, the runtime pre-flight gate
        # aborts before takeoff.
        if alive_rids:
            best_rid_int = min(alive_rids)
            best = next(h for h in finalized if int(h["reasoner_id"]) == best_rid_int)
        elif finalized:
            best = finalized[0]
        else:
            errs = [h.get("error") for h in finalized if h.get("error")]
            return _empty_result(
                grid_shape,
                f"all {n} reasoners broken (no grounded tour-plan observations): {errs[:3]}",
                error_kind="all_reasoners_broken",
                reason=f"{n}/{n} reasoners broken at stage 2/3",
            )

        if tool_cache_counters is not None:
            hits = int(tool_cache_counters.get("hits", 0))
            misses = int(tool_cache_counters.get("misses", 0))
            log.info("tool cache: %d hits / %d misses", hits, misses)
            timing_detail["compile_cache"] = {
                "tool_hits": hits,
                "tool_misses": misses,
            }

        resolver_evidence: list[EvidenceItem] = []

        elapsed = time.monotonic() - t0

        result: dict = {
            "reasoners": finalized,
            "ensemble": {
                "n_reasoners": n,
                "alive_rids": list(alive_rids),
                "broken_rids": sorted(broken_rids_set),
                "best_reasoner_id": best["reasoner_id"],
            },
            "alive_rids": list(alive_rids),
            "broken_rids": sorted(broken_rids_set),
            "best_reasoner_id": best["reasoner_id"],
            "instruction": instruction,
            "mission": inp.mission,
            "model": self.model,
            "program": best.get("program"),
            "receipt": best.get("receipt"),
            "resolver_evidence": resolver_evidence,
            "sam_concepts_union": list(union_concepts),
            "sam_concepts_union_specs": [
                {"class": s.get("class"), "roles": list(s.get("roles") or [])}
                for s in (union_result.union_specs or [])
            ],
            "discriminators_union": _build_discriminators_union(parseable),
            "unresolved_anchors": [],
            "warnings": [],
            "timing_ms": {
                "parse_phase": round(parse_phase_ms, 1),
                "sam_phase": round(sam_phase_ms, 1),
                "resolve_phase": round(resolve_phase_ms, 1),
                "broken_filter": round(filter_ms, 1),
                "total": round(elapsed * 1000, 1),
            },
            "timing_detail": dict(timing_detail),
            "compile_started_at": compile_started_at,
            "compile_finished_at": time.time(),
        }

        if not synthesize:
            # Mid-flight follow-on (delta) turn: the reasoners have re-armed
            # their observations; skip the whole-tour re-synthesis and the
            # tour.json write so the in-flight tour is not replaced. The
            # runner extends the live FeatureTour from these observations.
            log.info(
                "compile: synthesize=False (follow-on); returning %d "
                "alive reasoners without re-synthesizing the tour",
                len(alive_rids),
            )
            return result

        # Emit the synthesized tour artefact alongside the existing belief
        # output. ``plans_from_tour_plans`` adapts each alive reasoner's
        # submit_tour_plan output into a ReasonerPlan; the synthesizer
        # then dedups + orders the merged observation set by a shortest
        # straight-line path.
        try:
            from worlds.search.reasoning.receipt_to_plan import (
                plans_from_tour_plans,
            )
            from worlds.search.reasoning.tour_synth import (
                TourSynthesizerConfig,
                reasoner_plan_to_dict,
                synthesize_tour,
            )

            grid_h, grid_w = (
                (int(grid_shape[0]), int(grid_shape[1])) if grid_shape else (0, 0)
            )
            tile_x0, tile_y0 = (
                (float(tile_origin_xy[0]), float(tile_origin_xy[1]))
                if tile_origin_xy
                else (0.0, 0.0)
            )
            tile_bounds = (
                tile_x0,
                tile_y0,
                tile_x0 + grid_w * float(cell_size_m),
                tile_y0 + grid_h * float(cell_size_m),
            )

            # Tour altitude precedence: CompilerInput.start_altitude_m
            # (set by the runner via SearchLoop.update_compile's
            # altitude_m param) > sensor_config dict's altitude_m >
            # 50 m fallback. Matches the preview altitude path above.
            tour_altitude_m = 50.0
            start_alt = getattr(inp, "start_altitude_m", None)
            if start_alt is not None:
                try:
                    tour_altitude_m = float(start_alt)
                except (TypeError, ValueError):
                    pass
            sensor = getattr(inp, "sensor_config", None)
            if sensor is None:
                ws = getattr(inp, "world_state", None)
                sensor = getattr(ws, "sensor_config", None) if ws is not None else None
            if isinstance(sensor, dict) and "altitude_m" in sensor:
                try:
                    tour_altitude_m = float(sensor["altitude_m"])
                except (TypeError, ValueError):
                    pass

            tour_cfg = TourSynthesizerConfig(altitude_m=float(tour_altitude_m))
            start_xy_for_tour: tuple[float, float] = (
                float(tile_bounds[0] + 0.5 * (tile_bounds[2] - tile_bounds[0])),
                float(tile_bounds[1] + 0.5 * (tile_bounds[3] - tile_bounds[1])),
            )
            robot_pose = getattr(inp, "robot_pose", None)
            if robot_pose is not None:
                try:
                    start_xy_for_tour = (
                        float(robot_pose.x),
                        float(robot_pose.y),
                    )
                except AttributeError:
                    pass

            # ``alive_rids`` (from the broken filter) is the canonical
            # set of reasoners that contribute to the tour. Build a
            # filtered list whose order matches HID order, stashing each
            # reasoner's Stage 1 plan inline (stage1_plans is keyed by
            # reasoner_id, not included in the finalized dict by
            # default).
            alive_rid_set = set(alive_rids)
            valid_finalized = [
                dict(h)
                for h in finalized
                if int(h.get("reasoner_id", -1)) in alive_rid_set
                and not h.get("dropped")
            ]
            for vh in valid_finalized:
                rid = vh.get("reasoner_id")
                if rid is None:
                    continue
                plan_from_stage1 = (stage1_plans or {}).get(int(rid))
                if isinstance(plan_from_stage1, dict):
                    vh["plan"] = plan_from_stage1

            # Each alive reasoner's structured tour_plan_observations
            # (submit_tour_plan output); the broken filter admits no
            # reasoner without them.
            plans = plans_from_tour_plans(
                finalized=valid_finalized,
                intel_text=instruction,
            )

            # Parallel per-reasoner target_noun list (for tour.json's
            # per_reasoner_plans section).
            target_nouns_by_plan: list[str | None] = []
            for i, vh in enumerate(valid_finalized):
                plan_dict = vh.get("plan") if isinstance(vh.get("plan"), dict) else None
                tn = None
                if plan_dict:
                    tn = plan_dict.get("target_noun")
                target_nouns_by_plan.append(tn if isinstance(tn, str) else None)
            tour_stops = synthesize_tour(
                plans=plans,
                runtime_graph=inp.graph,
                start_xy=start_xy_for_tour,
                bounds=tile_bounds,
                cell_size_m=float(cell_size_m),
                cfg=tour_cfg,
                operator_text=instruction,
                intel_text=instruction,
                utility_text="",
                turn=int(workdir.turn_id),
                start_altitude_m=getattr(inp, "start_altitude_m", None),
                ortho_ground_z_m=getattr(inp, "ortho_ground_z_m", None),
            )
            per_reasoner_plans = [
                reasoner_plan_to_dict(
                    plan,
                    target_noun=target_nouns_by_plan[i]
                    if i < len(target_nouns_by_plan)
                    else None,
                    runtime_graph=inp.graph,
                    bounds=tile_bounds,
                    cell_size_m=float(cell_size_m),
                    cfg=tour_cfg,
                )
                for i, plan in enumerate(plans)
            ]
            workdir.write_tour(
                tour_stops,
                header={
                    "turn": int(workdir.turn_id),
                    "operator_text": instruction,
                    "intel_text": instruction,
                    "utility_text": "",
                    "spatial_scope": None,
                    "altitude_m": float(tour_altitude_m),
                    "tile_bounds": list(tile_bounds),
                    "start_xy": list(start_xy_for_tour),
                    "ordering_policy": "shortest_hamiltonian_path",
                    "per_reasoner_plans": per_reasoner_plans,
                    "fallback_mode": (
                        "no_plans"
                        if not plans
                        else ("empty_after_synthesis" if not tour_stops else None)
                    ),
                },
            )
            # Mirror the empty-tour signal onto the result dict as
            # ``error_kind`` / ``reason`` so downstream (the episode row)
            # can branch on a stable tag. Deliberately do NOT set
            # ``error``: that key gates ``search_loop.py``'s ``last_intel_text``
            # update, so setting it on the
            # empty-tour path would force the next frame to re-compile
            # the same instruction against the same world state and
            # produce the same empty result. The compile here did run
            # to completion; the empty tour is the result.
            if not tour_stops:
                if not plans:
                    detail = f"{len(valid_finalized)} finalized; plans_from_tour_plans yielded none"
                else:
                    from worlds.search.reasoning.tour_synth import (
                        is_reasoner_plan_broken,
                    )

                    broken = sum(1 for p in plans if is_reasoner_plan_broken(p))
                    detail = f"{broken}/{len(plans)} reasoners broken"
                result["error_kind"] = "no_resolvable_observation"
                result["reason"] = detail
                result.setdefault("warnings", []).append(
                    f"no_resolvable_observation: {detail}"
                )
                log.warning(
                    "tour synthesis emitted no stops [no_resolvable_observation]: %s",
                    detail,
                )
        except Exception as exc:
            if is_cuda_oom(exc):
                raise CompileInfraError(
                    f"pose-resolution CUDA fault: {exc}",
                    cause_tag="pose_resolution_oom",
                ) from exc
            log.exception("tour artefact emission failed; non-fatal")

        return result

    # ------------------------------------------------------------------
    # Phase helpers (called from compile())
    # ------------------------------------------------------------------

    def _phase_concept_union(
        self,
        *,
        parseable: list[dict],
        stats_out: dict[str, float] | None = None,
    ) -> ConceptUnionResult:
        """Run the cross-reasoner concept unionizer.

        No SAM image-mode call runs before takeoff: CityNav protocol
        fairness requires the drone to discover features in flight, not
        from a privileged top-down peek. The concept-union string-dedup
        step feeds the SAM concept union forwarded to the runtime.

        When ``stats_out`` is provided, fills it with ``concept_union_ms``
        for telemetry.
        """
        per_reasoner_specs: dict[int, list[tuple[str, str]]] = {
            h["reasoner_id"]: _extract_reasoner_concepts(h["parse_tree"])
            for h in parseable
        }
        proposals: dict[str, list[tuple[str, str]]] = {
            f"r{rid}": list(specs)
            for rid, specs in per_reasoner_specs.items()
            if specs
        }
        raw_count = sum(len(v) for v in proposals.values())

        from worlds.search.reasoning.concept_union import ConceptUnionBuilder

        union_builder = ConceptUnionBuilder()
        union_t0 = time.monotonic()
        union_result = union_builder.build(proposals)
        if stats_out is not None:
            stats_out["concept_union_ms"] = (time.monotonic() - union_t0) * 1000.0

        union_concepts = list(union_result.union)
        log.info(
            "Concept union: %d raw -> %d canonical",
            raw_count,
            len(union_concepts),
        )

        return union_result

    def _phase_broken_filter(self, *, finalized: list[dict]) -> dict:
        """Deterministic alive/broken partition over the finalized reasoners.

        A reasoner is broken iff it has zero ``tour_plan_observations``
        or every observation's ``question_ids`` references zero leaves
        with a non-empty ``referent_fid`` on the question tree. Alive
        reasoners contribute observations to the tour synth.

        The runtime pilot (examiner + per-stop reasoner round) owns
        target-yes decisions against live perception evidence; the
        broken filter is the only pre-flight signal the tour synth
        needs.
        """
        from worlds.search.reasoning.receipt_to_plan import plans_from_tour_plans
        from worlds.search.reasoning.tour_synth import is_reasoner_plan_broken

        plans = plans_from_tour_plans(finalized=finalized)
        alive_rids: list[int] = []
        broken_rids: list[int] = []
        for h, plan in zip(finalized, plans):
            rid = int(h["reasoner_id"])
            if h.get("dropped") or is_reasoner_plan_broken(plan):
                broken_rids.append(rid)
            else:
                alive_rids.append(rid)
        broken_set = set(broken_rids)
        # Distinguish short-m@k culls (deliberate cancellation, no
        # observations) from genuinely broken plans using the race summary.
        _race = self._last_stage2_first_m or self._last_stage123_race or {}
        _culled = {
            int(r)
            for r in (
                _race.get("cancelled_reasoners")
                or _race.get("cancelled_indices")
                or []
            )
        }
        culled_rids = sorted(_culled & broken_set)
        log.info(
            "Broken filter: %d alive, %d broken / %d culled (short-m@k) "
            "(alive=%s broken=%s culled=%s)",
            len(alive_rids),
            len(broken_rids) - len(culled_rids),
            len(culled_rids),
            alive_rids,
            sorted(broken_set - _culled),
            culled_rids,
        )
        return {"alive_rids": alive_rids, "broken_rids": broken_rids}
