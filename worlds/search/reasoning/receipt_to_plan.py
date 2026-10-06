"""The tour plans Ask commits, as tour synthesis's ``ReasonerPlan`` (§III-C, Algorithm 1 lines 3–5).

At Ask, each reasoner commits its tour plan as one structured reply
(``ask.py``, schema ``SUBMIT_TOUR_PLAN_SCHEMA``), and
``plans_from_tour_plans`` turns it into ``ReasonerPlan`` objects. The planner places the poses downstream, a
nadir view over each leaf's object; this adapter authors none.
"""

from __future__ import annotations

from worlds.search.reasoning.tour_synth import (
    ReasonerPlan,
    Observation,
)


def plans_from_tour_plans(*, finalized: list[dict]) -> list[ReasonerPlan]:
    """Build ReasonerPlans from each reasoner's committed tour plan.

    The reasoner's finalized dict carries ``questions`` (the Question
    forest) and ``tour_plan_observations``, already cleaned by
    ``question_tree.clean_observations`` (a grounded ``target_fid``, the
    surviving ``question_ids``, a clamped ``priority``, the
    ``intel_target``); each becomes an :class:`Observation`. Reasoners
    with no observations produce an empty plan and contribute nothing to
    the aggregate.
    """
    return [
        ReasonerPlan(
            rid=int(rec["reasoner_id"]),
            observations=[Observation(**o) for o in rec.get("tour_plan_observations") or []],
            questions=[dict(n) for n in rec.get("questions") or [] if isinstance(n, dict)],
        )
        for rec in finalized
    ]

__all__ = [
    "plans_from_tour_plans",
]
