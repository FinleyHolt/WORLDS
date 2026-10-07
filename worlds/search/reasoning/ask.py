"""Ask: a Reasoner commits its tour plan (§III-C "Question–viewpoint proposal", Algorithm 1 line 3).

Once Ground ends, the Reasoner is handed the Ask packet: the anchor
names its receipt must cover, the feature ids it grounded, and the
observations rubric. It replies with one JSON object against
``packets.SUBMIT_TOUR_PLAN_SCHEMA``: its resolved and unresolved bindings,
the question forest (yes/no questions about specific graph objects) and
the observations that would answer them. :func:`run_ask` validates the
plan (``question_tree``) against the set Ground grounded and drops every
binding candidate outside it; a plan that keeps no question, no
observation or some binding's every candidate because it named ungrounded
objects is re-asked with those ids named, at most ``MAX_ASK_GROUNDING_REPAIR`` times,
and then the Reasoner is dropped. The grammar enforces the plan's shape,
not its references, so this repair is the only way to close that gap. The
accepted plan's bindings become the receipt the rest of the pipeline reads
(:func:`combine_split_bindings`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    ReasonerDropped,
    back_off_or_drop,
)
from worlds.search.reasoning.packets import SUBMIT_TOUR_PLAN_SCHEMA, build_tour_plan_packet, for_arm
from worlds.search.reasoning.question_tree import (
    clean_observations,
    coerce_array_arg,
    validate_question_tree,
)
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.repair_turns import (
    ASK_GROUNDING_POLICY,
    ask_grounding_findings,
    commit_repair,
)

log = logging.getLogger(__name__)

#: Consecutive transient LLM errors before the Reasoner is dropped (as Ground's).
MAX_ASK_TRANSIENT: int = 12
#: Re-asks of a plan that grounds no question or no observation: a plan
#: that grounds nothing is a hard failure, so two informative repairs are
#: the budget before the Reasoner is dropped.
MAX_ASK_GROUNDING_REPAIR: int = 2


def expected_anchor_names(plan: dict) -> list[str]:
    """Names the tour-plan receipt is expected to cover.

    ``target_noun`` first, then every ``anchors[*].name_or_concept``,
    then every ``sam_concepts[*].class`` whose ``role == "anchor"``.
    De-duplicated and stripped; the Ask packet quotes them back to
    the reasoner under "Names to cover", naming the three sources.

    SAM-segmented concepts that the operator named for spatial
    grounding are first-class anchors regardless of whether they
    prebake as named OSM features. The reasoner must address them in
    the receipt (binding to a feature it grounded, or marking
    unresolved). A runtime detection is just as valid a spatial anchor
    as a named OSM feature; the operator chose to use it, so we treat
    it as load-bearing.
    """
    out: list[str] = []
    target_noun = str((plan or {}).get("target_noun") or "").strip()
    if target_noun:
        out.append(target_noun)
    for anchor in (plan or {}).get("anchors") or []:
        if not isinstance(anchor, dict):
            continue
        name = str(anchor.get("name_or_concept") or "").strip()
        if name and name not in out:
            out.append(name)
    for sc in (plan or {}).get("sam_concepts") or []:
        if not isinstance(sc, dict):
            continue
        if str(sc.get("role") or "").strip().lower() != "anchor":
            continue
        cls = str(sc.get("class") or "").strip()
        if cls and cls not in out:
            out.append(cls)
    return out


@dataclass
class AskResult:
    """An accepted tour plan: its receipt (one ``bindings`` list), and its
    observations and question forest as the validators kept them."""

    receipt: dict
    observations: list[dict]
    questions: list[dict]


@dataclass
class _Validated:
    """One tour-plan commit through the validators."""

    questions: list[dict]
    question_drops: list[dict]
    observations: list[dict]
    observation_drops: list[dict]
    valid_leaf_ids: set[str]
    n_raw_questions: int
    n_raw_observations: int


def _validate(
    payload: dict, *, grounded_fids: set[str], rid_tag: str
) -> _Validated:
    """The question forest first (the observations cite its prefixed leaf
    ids), then the observations."""
    raw_observations = coerce_array_arg(payload.get("observations"))
    raw_questions = coerce_array_arg(payload.get("questions"))
    questions, question_drops, id_remap = validate_question_tree(
        raw_questions,
        grounded_fids=grounded_fids,
        rid_tag=rid_tag,
    )
    valid_leaf_ids = {
        node["id"]
        for node in questions
        if isinstance(node, dict) and node.get("kind") == "leaf"
    }
    observations, observation_drops = clean_observations(
        raw_observations,
        grounded_fids=grounded_fids,
        valid_leaf_ids=valid_leaf_ids,
        id_remap=id_remap,
        rid_tag=rid_tag,
    )
    return _Validated(
        questions=questions,
        question_drops=question_drops,
        observations=observations,
        observation_drops=observation_drops,
        valid_leaf_ids=valid_leaf_ids,
        n_raw_questions=len(raw_questions),
        n_raw_observations=len(raw_observations),
    )


# ---------------------------------------------------------------------------
# The receipt: the plan's bindings, as the rest of the pipeline reads them
# ---------------------------------------------------------------------------


def clean_candidate_list(candidates: list[dict] | None) -> list[dict]:
    """Return a validated copy of ``candidates`` preserving order.

    The list is the reasoner agent's ranking: index 0 is its best,
    later entries are progressively weaker alternatives. Order is
    load-bearing and is preserved verbatim. Filters out entries with a
    missing / non-string ``feature_id``, coerces ``reason`` to string
    (empty if missing), and carries ``co_equal_with_prev`` as a bool
    (default ``False``) marking a candidate the agent judged
    indistinguishable from the one before it on the resolved
    predicates. Returns ``[]`` when no candidate survives; caller must
    treat that as an unresolved binding.
    """
    if not isinstance(candidates, list):
        return []
    cleaned: list[dict] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            continue
        reason = c.get("reason")
        entry = {
            "feature_id": fid.strip(),
            "reason": str(reason) if isinstance(reason, str) else "",
            "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
        }
        # The first surviving candidate has no predecessor to tie with.
        if not cleaned:
            entry["co_equal_with_prev"] = False
        cleaned.append(entry)
    return cleaned


def combine_split_bindings(receipt: dict | None) -> dict:
    """Collapse ``{resolved_bindings, unresolved_bindings}`` into a single
    ``{bindings, unresolved}`` list downstream consumers read.

    The reasoner emits the schema's two non-nullable arrays; the rest of
    the pipeline (tour synthesizer, runtime per-stop examiner) reads a
    single combined ``bindings`` list. Each
    resolved entry carries its ``candidates`` list verbatim, in the
    reasoner agent's order (index 0 = its best); unresolved entries
    carry no ``candidates`` key.

    Returns the input dict augmented in place with ``bindings`` and
    ``unresolved`` keys. Idempotent: if ``bindings`` already exists,
    returns the receipt unchanged.
    """
    if not isinstance(receipt, dict):
        return {"bindings": [], "unresolved": []}
    if "bindings" in receipt and isinstance(receipt["bindings"], list):
        # Already in flattened shape (e.g. read from a checkpointed run).
        return receipt
    bindings: list[dict] = []
    for b in receipt.get("resolved_bindings") or []:
        if not isinstance(b, dict):
            continue
        candidates = clean_candidate_list(b.get("candidates"))
        # If the resolved binding lost every candidate during
        # cleaning, demote to unresolved so downstream consumers
        # don't see a "resolved" binding with no fids.
        if not candidates:
            bindings.append(
                {
                    "name": b.get("name"),
                    "status": "unresolved",
                    "reason": (
                        (b.get("reason") or "")
                        + " [resolver emitted no valid candidates]"
                    ).strip(),
                }
            )
            continue
        bindings.append(
            {
                "name": b.get("name"),
                "status": "resolved",
                "candidates": candidates,
                "reason": b.get("reason"),
            }
        )
    unresolved_names: list[str] = []
    for b in receipt.get("unresolved_bindings") or []:
        if not isinstance(b, dict):
            continue
        name = b.get("name")
        bindings.append(
            {
                "name": name,
                "status": "unresolved",
                "reason": b.get("reason"),
            }
        )
        if isinstance(name, str) and name.strip():
            unresolved_names.append(name.strip())
    # Pick up any resolved entries that were demoted to unresolved by
    # the empty-candidates branch above; their names belong in the
    # unresolved list too.
    for b in bindings:
        if (
            isinstance(b, dict)
            and b.get("status") == "unresolved"
            and isinstance(b.get("name"), str)
            and b["name"].strip()
            and b["name"].strip() not in unresolved_names
        ):
            unresolved_names.append(b["name"].strip())
    receipt["bindings"] = bindings
    receipt["unresolved"] = unresolved_names
    return receipt


def _drop_ungrounded_candidates(payload: dict, grounded_fids: set[str]) -> tuple[list[str], bool]:
    """Strip every binding candidate whose ``feature_id`` is not in
    ``grounded_fids`` from ``payload`` in place. Returns the dropped ids
    and whether a binding lost every candidate it named."""
    dropped: list[str] = []
    emptied = False
    for b in payload.get("resolved_bindings") or []:
        if not isinstance(b, dict) or not isinstance(b.get("candidates"), list):
            continue
        kept, lost = [], []
        for c in b["candidates"]:
            fid = c.get("feature_id") if isinstance(c, dict) else None
            if isinstance(fid, str) and fid.strip() and fid.strip() not in grounded_fids:
                lost.append(fid.strip())
            else:
                kept.append(c)
        if lost:
            b["candidates"] = kept
            dropped.extend(lost)
            emptied = emptied or not clean_candidate_list(kept)
    return dropped, emptied


def _receipt(payload: dict) -> dict:
    """The plan's bindings as one ``bindings`` list (the shape the tour
    synthesizer and the stop packets read)."""
    return combine_split_bindings(
        {
            "resolved_bindings": payload.get("resolved_bindings") or [],
            "unresolved_bindings": payload.get("unresolved_bindings") or [],
        }
    )


def run_ask(
    reasoner: Reasoner,
    *,
    grounded: set[str],
    expected_anchors: list[str],
    sam_concept_union: list[str] | None,
    rid_tag: str,
    examiner_enabled: bool,
) -> AskResult:
    """Ask for the tour plan and validate it until it is accepted.

    Raises :class:`ReasonerDropped` when no question or no observation
    survives once the grounding repairs are spent, or after :data:`MAX_ASK_TRANSIENT` transient errors in a row.
    """
    reasoner.append_user(
        build_tour_plan_packet(
            expected_anchors=list(expected_anchors),
            grounded_feature_ids=sorted(grounded),
            sam_concept_union=list(sam_concept_union or []),
            examiner_enabled=examiner_enabled,
        )
    )
    schema = for_arm(SUBMIT_TOUR_PLAN_SCHEMA, examiner_enabled)
    transient_failures = 0
    grounding_repairs = 0
    while True:
        try:
            payload = reasoner.step_structured(
                schema,
                schema_name="stage2_tour_plan",
            )
        except RETRIABLE_LLM_ERRORS as exc:
            transient_failures += 1
            back_off_or_drop(
                exc,
                attempt=transient_failures,
                limit=MAX_ASK_TRANSIENT,
                rid_tag=rid_tag,
                stage="ask",
                phase="tour_plan",
            )
            continue

        grounded_fids = set(grounded)
        candidate_drops, binding_emptied = _drop_ungrounded_candidates(payload, grounded_fids)
        checked = _validate(
            payload, grounded_fids=grounded_fids, rid_tag=rid_tag
        )
        findings = ask_grounding_findings(
            question_drops=checked.question_drops,
            observation_drops=checked.observation_drops,
            candidate_drops=candidate_drops,
            grounded_fids=grounded_fids,
        )
        tour_empty = not checked.valid_leaf_ids or not checked.observations
        if findings and (tour_empty or binding_emptied) and grounding_repairs < MAX_ASK_GROUNDING_REPAIR:
            grounding_repairs += 1
            commit_repair(reasoner=reasoner, policy=ASK_GROUNDING_POLICY, findings=findings)
            continue

        if not checked.valid_leaf_ids:
            raise ReasonerDropped(
                f"ask_no_valid_leaf_questions: raw={checked.n_raw_questions} "
                f"drops={[d.get('reason') for d in checked.question_drops]}"
            )
        if not checked.observations:
            raise ReasonerDropped(
                f"ask_no_clean_observations: raw={checked.n_raw_observations} "
                f"drops={[d['reason'] for d in checked.observation_drops]}"
            )
        break

    # A leaf no observation cites stays in the forest (a partly-used tree
    # still helps); it is only logged.
    referenced_leaves = {
        qid for obs in checked.observations for qid in obs.get("question_ids") or []
    }
    unused = sorted(checked.valid_leaf_ids - referenced_leaves)
    if unused:
        log.info(
            "%s question-tree: %d leaves unused by any observation: %s",
            rid_tag,
            len(unused),
            unused,
        )

    receipt = _receipt(payload)
    log.info(
        "%s ask: tour plan committed (%d bindings)",
        rid_tag,
        len((receipt or {}).get("bindings") or []),
    )
    return AskResult(
        receipt=receipt,
        observations=checked.observations,
        questions=checked.questions,
    )
