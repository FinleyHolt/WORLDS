"""Bridge from Stage 2 receipts to tour-synth ``ReasonerPlan``.

Stage 2 reasoners emit a ``submit_tour_plan`` tool call directly, and
``plans_from_tour_plans`` turns that structured output into
``ReasonerPlan`` objects. When a finalized reasoner carries no
structured tour-plan output (a catastrophic structured-output
failure), ``plans_from_finalized`` falls back to this adapter, which
builds an equivalent observation list from the receipt's resolved
bindings so the tour synthesizer still has real input. The
deterministic resolver picks poses downstream from each emitted
``Observation``; this adapter does not author poses.

Per-binding semantics:

  - Target bindings (those naming the operator's ``target_noun``)
    become observations with full priority.

  - Anchor bindings become observations with a reduced
    ``ANCHOR_PRIORITY_SCALE`` (default 0.4). The drone still passes
    over them so per-frame perception accumulates evidence about the
    named anchor, but they rank below target observations in
    cross-reasoner dedup.

  - Unresolved bindings are dropped (no fid to ground against).

The split between target and anchor uses the Stage-1 plan's
``target_noun`` field, which the orchestrator stamps onto each
finalized reasoner under ``finalized["plan"]``. When the plan is
missing, the first resolved binding is treated as the target.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from typing import cast

from worlds.search.parse_compile.tour_synth import (
    ReasonerPlan,
    Observation,
    ViewFace,
    ViewIntent,
)


# Anchor observations are still visited for cross-frame evidence
# accumulation, but at lower priority so target candidates outrank
# them in cross-reasoner dedup. Tune via TourSynthesizerConfig in a
# follow-up; for now this is a per-adapter scalar.
ANCHOR_PRIORITY_SCALE: float = 0.4


# View intent / face / anchor cues are LLM-populated when the reasoner
# emits ``submit_tour_plan`` directly. The receipt-only fallback
# adapter (used when the reasoner's tour-plan output is missing) leaves
# the directional fields at their dataclass defaults ("any" / None);
# the deterministic resolver downstream picks a centroid-aligned
# fallback pose for those observations.


log = logging.getLogger(__name__)


def _collect_predicates(receipt: dict | None) -> tuple[list[str], list[str]]:
    """Predicate sets for the waypoints.

    Returns ``(expected, required)`` lists. ``expected`` includes every
    operator concept mentioned in ``open_questions``; ``required`` is
    the subset flagged with ``priority='high'`` (the operator
    discriminators).
    """
    if not isinstance(receipt, dict):
        return [], []
    expected: list[str] = []
    required: list[str] = []
    for q in receipt.get("open_questions") or []:
        if not isinstance(q, dict):
            continue
        concept = str(q.get("concept") or "").strip()
        if not concept:
            continue
        expected.append(concept)
        prio = str(q.get("priority") or "").strip().lower()
        if prio == "high":
            required.append(concept)
    return expected, required


def _normalise_name(name: str | None) -> str:
    if not isinstance(name, str):
        return ""
    return re.sub(r"\s+", " ", name).strip().casefold()


def _target_names_from_plan(plan: dict | None) -> set[str]:
    """Collect names the Stage 1 plan called out as the target.

    The plan stamps ``target_noun`` (and historical aliases). The
    receipt's binding names quote whatever the reasoner wrote in Stage 1's
    plan, with capitalisation and incidental whitespace; matching by
    case-folded normalised string covers the typical cases.
    """
    if not isinstance(plan, dict):
        return set()
    names: set[str] = set()
    for key in ("target_noun", "target", "subject"):
        v = plan.get(key)
        if isinstance(v, str) and v.strip():
            names.add(_normalise_name(v))
    return names


def _classify_binding(
    binding_name: str,
    target_names: set[str],
) -> tuple[bool, str]:
    """Return ``(is_target, normalised_name)``.

    Matching is permissive: exact normalised equality OR the binding
    name's last whitespace-token matches the target's last token (so
    ``Building`` matches ``building``, ``red car`` matches ``car``).
    """
    norm = _normalise_name(binding_name)
    if not norm:
        return False, norm
    if norm in target_names:
        return True, norm
    # Token-suffix match (handles "the building" vs "building").
    last_tok = norm.split()[-1] if norm.split() else norm
    for t in target_names:
        if not t:
            continue
        if last_tok == _normalise_name(t).split()[-1]:
            return True, norm
    return False, norm


def _candidates_by_binding(
    receipt: dict | None,
) -> list[tuple[str, list[dict]]]:
    """Yield ``(binding_name, candidates)`` in receipt order.

    Receipts split bindings into resolved + unresolved; only the
    resolved side carries candidates. We preserve order so the first
    resolved binding tends to be the target (Stage 1 names target_noun
    first), even when the plan field is missing.
    """
    out: list[tuple[str, list[dict]]] = []
    if not isinstance(receipt, dict):
        return out
    for binding in receipt.get("resolved_bindings") or []:
        if not isinstance(binding, dict):
            continue
        name = str(binding.get("name") or "")
        cands = [c for c in (binding.get("candidates") or []) if isinstance(c, dict)]
        if cands:
            out.append((name, cands))
    return out


def receipt_to_plan(
    *,
    h_index: int,
    receipt: dict | None,
    runtime_graph: Any,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    altitude_m: float,
    intel_text: str = "",
    target_names: set[str] | None = None,
    height_map: Any | None = None,
    sensor_config: dict | str | None = None,
) -> ReasonerPlan:
    """Synthesise a ReasonerPlan (observations only) from a Stage 2 receipt.

    For each resolved binding:

      - Classify as target or anchor by matching ``binding.name``
        against ``target_names`` (the Stage 1 plan's
        ``target_noun``). First binding wins as a fallback target
        when ``target_names`` is empty.
      - For each candidate fid in the binding, emit one
        :class:`Observation` whose ``target_fid`` is the candidate,
        ``questions`` is the union of the receipt's required +
        expected predicates, ``priority`` derives from the candidate's
        rank in the reasoner agent's ordered list (index 0 = its
        best) scaled by ``ANCHOR_PRIORITY_SCALE`` for anchor bindings,
        and ``view_intent`` / ``view_face`` / ``view_from_fid``
        stay at the dataclass defaults. The deterministic resolver
        downstream computes a pose per observation.
    """
    del runtime_graph, bounds, cell_size_m, altitude_m
    del height_map, sensor_config

    if not isinstance(receipt, dict):
        return ReasonerPlan(
            h_index=h_index,
            observations=[],
            bindings_receipt=receipt or {},
            intel_text=intel_text,
        )

    expected_predicates, required_predicates = _collect_predicates(receipt)

    target_names = target_names or set()
    bindings = _candidates_by_binding(receipt)

    # When the Stage 1 plan was lost, treat the first resolved
    # binding as the target; downstream reasoners put target_noun first
    # so this matches the empirical Stage 2 ordering.
    has_explicit_target = bool(target_names)

    questions: list[str] = []
    seen_q: set[str] = set()
    for predicate_list in (required_predicates, expected_predicates):
        for p in predicate_list:
            norm = (p or "").strip()
            key = norm.casefold()
            if not key or key in seen_q:
                continue
            seen_q.add(key)
            questions.append(norm)

    # Build a flat per-(question, fid) Question forest. The receipt
    # fallback path has no real composition structure, so every leaf is
    # its own root. Leaf ids are namespaced by reasoner so they stay
    # globally unique once the runtime stitches plans together.
    prefix = f"r{int(h_index)}::"
    leaf_nodes: list[dict] = []
    leaf_by_text_ref: dict[tuple[str, str], str] = {}
    next_seq = 0

    def _ensure_leaf(text: str, fid: str) -> str:
        nonlocal next_seq
        key = (text.casefold(), fid)
        if key in leaf_by_text_ref:
            return leaf_by_text_ref[key]
        lid = f"{prefix}legacy_q_{next_seq}"
        next_seq += 1
        leaf_by_text_ref[key] = lid
        leaf_nodes.append(
            {
                "id": lid,
                "parent_id": None,
                "kind": "leaf",
                "text": text,
                "referent_fid": fid,
                "attribute_axis": "other",
                "expected_sam_classes": [],
                "composition_rule": None,
                "children_weights": None,
            }
        )
        return lid

    observations: list[Observation] = []
    seen_fids: set[str] = set()
    for binding_idx, (binding_name, candidates) in enumerate(bindings):
        if has_explicit_target:
            is_target, _ = _classify_binding(binding_name, target_names)
        else:
            is_target = binding_idx == 0
        priority_scale = 1.0 if is_target else ANCHOR_PRIORITY_SCALE
        n_cand = len(candidates) or 1
        for cand_idx, cand in enumerate(candidates):
            fid = str(cand.get("feature_id") or "").strip()
            if not fid or fid in seen_fids:
                continue
            # The reasoner agent's ranking drives priority: index 0
            # (its best) gets the full scale, later alternatives decay
            # linearly but stay strictly positive so every candidate is
            # still scheduled a stop.
            rank_frac = 1.0 - (cand_idx / n_cand)
            priority = priority_scale * rank_frac
            if priority <= 0.0:
                continue
            qid_list = [_ensure_leaf(q, fid) for q in questions] or [
                _ensure_leaf("What is visible at this target?", fid)
            ]
            observations.append(
                Observation(
                    target_fid=fid,
                    target_pose=None,
                    question_ids=qid_list,
                    priority=float(priority),
                    view_intent="any",
                    view_face="any",
                    view_from_fid=None,
                    intel_target=binding_name.strip(),
                )
            )
            seen_fids.add(fid)

    return ReasonerPlan(
        h_index=h_index,
        observations=observations,
        questions=leaf_nodes,
        bindings_receipt=receipt,
        intel_text=intel_text,
    )


def plans_from_finalized(
    *,
    finalized: list[dict],
    runtime_graph: Any,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    altitude_m: float,
    intel_text: str = "",
    height_map: Any | None = None,
    sensor_config: dict | str | None = None,
) -> list[ReasonerPlan]:
    """Per-reasoner ``ReasonerPlan`` list from a finalized list.

    Caller is expected to pre-filter ``finalized`` to the valid set.
    The adapter lifts ``target_noun`` from each reasoner's Stage 1
    plan so the receipt_to_plan target/anchor split is plan-aware.
    """
    out: list[ReasonerPlan] = []
    for i, h in enumerate(finalized):
        if not isinstance(h, dict):
            continue
        receipt = h.get("stage2_receipt")
        rid = h.get("reasoner_id")
        h_index = int(rid) if rid is not None else int(i)
        plan_dict = h.get("plan") if isinstance(h.get("plan"), dict) else None
        target_names = _target_names_from_plan(plan_dict)
        out.append(
            receipt_to_plan(
                h_index=h_index,
                receipt=receipt if isinstance(receipt, dict) else None,
                runtime_graph=runtime_graph,
                bounds=bounds,
                cell_size_m=cell_size_m,
                altitude_m=altitude_m,
                intel_text=intel_text,
                target_names=target_names,
                height_map=height_map,
                sensor_config=sensor_config,
            )
        )
    return out


_ALLOWED_VIEW_INTENTS = {"top_down", "side", "any"}
_ALLOWED_VIEW_FACES = {"north", "south", "east", "west", "principal", "any"}


def _coerce_view_intent(value: Any) -> str:
    s = str(value or "").strip().lower()
    return s if s in _ALLOWED_VIEW_INTENTS else "any"


def _coerce_view_face(value: Any) -> str:
    s = str(value or "").strip().lower()
    return s if s in _ALLOWED_VIEW_FACES else "any"


def _coerce_optional_fid(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() == "null":
            return None
        return s
    return None


def plans_from_tour_plans(
    *,
    finalized: list[dict],
    altitude_m: float,
    intel_text: str = "",
) -> list[ReasonerPlan]:
    """Build ReasonerPlans from each reasoner's submit_tour_plan output.

    The reasoner emits both ``questions`` (the Question forest) and
    ``tour_plan_observations`` (each entry carrying ``question_ids``)
    on the finalized dict. This adapter coerces each entry into an
    :class:`Observation` and lifts the tree through; the deterministic
    resolver downstream picks the pose.

    Reasoners with empty ``tour_plan_observations`` produce an empty
    plan and contribute nothing to the aggregate.

    ``altitude_m`` is retained for signature compatibility but no
    longer consumed since the reasoner does not author poses.
    """
    del altitude_m

    out: list[ReasonerPlan] = []
    for i, h in enumerate(finalized):
        if not isinstance(h, dict):
            continue
        rid = h.get("reasoner_id")
        h_index = int(rid) if rid is not None else int(i)
        raw_observations = h.get("tour_plan_observations") or []
        raw_questions = h.get("questions") or []
        questions: list[dict] = [
            dict(node) for node in raw_questions if isinstance(node, dict)
        ]
        observations: list[Observation] = []
        for o in raw_observations:
            if not isinstance(o, dict):
                continue
            try:
                obs_priority = float(o.get("priority") or 0.0)
            except (TypeError, ValueError):
                obs_priority = 0.0
            question_ids: list[str] = []
            seen: set[str] = set()
            for qid_raw in o.get("question_ids") or []:
                if not isinstance(qid_raw, str):
                    continue
                qid = qid_raw.strip()
                if not qid or qid in seen:
                    continue
                seen.add(qid)
                question_ids.append(qid)
            tp = o.get("target_pose")
            target_pose: tuple[float, float] | None = None
            if isinstance(tp, (list, tuple)) and len(tp) == 2:
                try:
                    target_pose = (float(tp[0]), float(tp[1]))
                except (TypeError, ValueError):
                    target_pose = None
            target_fid = _coerce_optional_fid(o.get("target_fid"))
            if target_fid is None and target_pose is None:
                # Schema-required invariant; defensive on input drift.
                continue
            observations.append(
                Observation(
                    target_fid=target_fid,
                    target_pose=target_pose,
                    question_ids=question_ids,
                    priority=max(0.0, min(1.0, obs_priority)),
                    view_intent=cast(
                        ViewIntent, _coerce_view_intent(o.get("view_intent"))
                    ),
                    view_face=cast(ViewFace, _coerce_view_face(o.get("view_face"))),
                    view_from_fid=_coerce_optional_fid(o.get("view_from_fid")),
                    intel_target=str(o.get("intel_target") or "").strip(),
                )
            )
        receipt = (
            h.get("stage2_receipt") if isinstance(h.get("stage2_receipt"), dict) else {}
        )
        out.append(
            ReasonerPlan(
                h_index=h_index,
                observations=observations,
                questions=questions,
                bindings_receipt=receipt or {},
                intel_text=intel_text,
            )
        )
    return out


__all__ = [
    "plans_from_finalized",
    "plans_from_tour_plans",
    "receipt_to_plan",
]
