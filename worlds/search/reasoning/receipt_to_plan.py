"""Bridge from Stage 2 tour plans to tour-synth ``ReasonerPlan``.

Stage 2 reasoners emit a ``submit_tour_plan`` tool call directly, and
``plans_from_tour_plans`` turns that structured output into
``ReasonerPlan`` objects. The deterministic resolver picks poses
downstream from each emitted ``Observation``; this adapter does not
author poses.
"""

from __future__ import annotations

from typing import Any, cast

from worlds.search.reasoning.tour_synth import (
    ReasonerPlan,
    Observation,
    ViewFace,
    ViewIntent,
)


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
    """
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
    "plans_from_tour_plans",
]
