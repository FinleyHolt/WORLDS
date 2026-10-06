"""Ask: a Reasoner commits its tour plan (§III-C "Question–viewpoint proposal", Algorithm 1 line 3).

Once Ground ends, the Reasoner is handed the TOUR PLAN packet: the anchor
names its receipt must cover, the feature ids it grounded, and the
observations rubric. It replies with one structured ``submit_tour_plan``
(``packets.SUBMIT_TOUR_PLAN_SCHEMA``): its resolved and unresolved bindings,
the question forest (yes/no questions about specific graph objects) and
the observations that would answer them. :func:`run_ask` validates the
plan (``question_tree``) against the set Ground grounded; a plan that keeps
no question or no observation because it named ungrounded objects is
re-asked with those ids named, at most ``MAX_ASK_GROUNDING_REPAIR`` times,
and then the Reasoner is dropped. The grammar enforces the plan's shape,
not its references, so this repair is the only way to close that gap. The
accepted plan's bindings become the receipt the rest of the pipeline reads
(:func:`combine_split_bindings`, each binding with an ``evidence_kind``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from worlds.search.llm.tools import ToolContext
from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    ReasonerDropped,
    back_off_or_drop,
)
from worlds.search.reasoning.packets import SUBMIT_TOUR_PLAN_SCHEMA, build_tour_plan_packet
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
from worlds.search.reasoning.tool_dispatch import GroundToolHistory

log = logging.getLogger(__name__)

#: Consecutive transient LLM errors before the Reasoner is dropped (as Ground's).
MAX_ASK_TRANSIENT: int = 12
#: Re-asks of a plan that grounds no question or no observation.
MAX_ASK_GROUNDING_REPAIR: int = ASK_GROUNDING_POLICY.max_attempts


def expected_anchor_names(plan: dict) -> list[str]:
    """Names the tour-plan receipt is expected to cover.

    ``target_noun`` first, then every ``anchors[*].name_or_concept``,
    then every ``sam_concepts[*].class`` whose ``role == "anchor"``.
    De-duplicated and stripped; the TOUR PLAN packet quotes them back to
    the reasoner.

    SAM-segmented concepts that the operator named for spatial
    grounding are first-class anchors regardless of whether they
    prebake as named OSM features. The reasoner must address them in
    the receipt (binding to a detected_<N> SAM mask via
    evidence_kind=sam, or marking unresolved). A runtime detection
    is just as valid a spatial anchor as a named OSM feature; the
    operator chose to use it, so we treat it as load-bearing.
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
    payload: dict, *, grounded_fids: set[str], rid_tag: str, transcript: list[dict]
) -> _Validated:
    """The question forest first (the observations cite its prefixed leaf
    ids), then the observations; each validator's drops land on the
    transcript."""
    raw_observations = coerce_array_arg(payload.get("observations"))
    raw_questions = coerce_array_arg(payload.get("questions"))
    questions, question_drops, id_remap = validate_question_tree(
        raw_questions,
        grounded_fids=grounded_fids,
        rid_tag=rid_tag,
    )
    if question_drops:
        transcript.append(
            {
                "stage": "tools",
                "kind": "question_tree_validator",
                "drops": question_drops,
                "raw_count": len(raw_questions),
                "clean_count": len(questions),
            }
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
    if observation_drops:
        transcript.append(
            {
                "stage": "tools",
                "kind": "observation_cleaner",
                "drops": observation_drops,
                "raw_count": len(raw_observations),
                "clean_count": len(observations),
            }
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


def infer_evidence_kind(
    *,
    feature_id: str | None,
    status: str | None,
    feature_index: dict | None,
) -> str:
    """Best-effort evidence_kind back-fill when the reasoner omitted the field.

    Returns one of ``"sam"``, ``"prebake"``, ``"geometric"``,
    ``"unresolved"``. Used when a tour-plan receipt commits without the
    ``evidence_kind`` field, or when synthesising a receipt
    server-side. Caller picks a representative feature_id from the
    binding's ``candidates`` list (``candidates[0]``, the reasoner
    agent's best) since every candidate in one binding shares the same
    source_tier in practice.

    Heuristic:
      - status == "unresolved" or feature_id is empty → "unresolved".
      - feature_id is in feature_index AND its feature.source_tier is
        "runtime_detection" → "sam".
      - Otherwise → "prebake". "geometric" cannot be inferred from a
        single feature_id (it's a multi-feature anchor concept) so we
        defer to the reasoner's declaration; if absent, fall through to
        "prebake".
    """
    if (status or "").lower() == "unresolved" or not feature_id:
        return "unresolved"
    fid = str(feature_id)
    info = (feature_index or {}).get(fid) or {}
    feat = info.get("feature") or {}
    if isinstance(feat, dict) and feat.get("source_tier") == "runtime_detection":
        return "sam"
    return "prebake"


def top_candidate_feature_id(binding: dict | None) -> str | None:
    """Return the reasoner agent's best candidate fid, or ``None``.

    The candidates list is ordered: ``candidates[0]`` is the
    reasoner agent's best, later entries are progressively weaker
    alternatives. Returns the first valid entry's ``feature_id``. Used
    by call sites that need a single representative fid for a
    multi-candidate resolved binding (visualisation lookups,
    evidence_kind backfill, the prebake-snap target picker).
    """
    if not isinstance(binding, dict):
        return None
    candidates = binding.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    for c in candidates:
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if isinstance(fid, str) and fid.strip():
            return fid.strip()
    return None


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
                    "evidence_kind": "unresolved",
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
                "evidence_kind": b.get("evidence_kind"),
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
                "evidence_kind": "unresolved",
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


def _receipt(payload: dict, ctx: ToolContext) -> dict:
    """The plan's bindings as one ``bindings`` list (the shape the tour
    synthesizer and the stop packets read), each carrying an
    ``evidence_kind``.

    The schema makes ``evidence_kind`` optional, so a binding the Reasoner
    committed without one gets one inferred from the feature index of its
    top-ranked candidate (``candidates[0]``; every candidate in one binding
    shares a source tier in practice).
    """
    receipt = combine_split_bindings(
        {
            "resolved_bindings": payload.get("resolved_bindings") or [],
            "unresolved_bindings": payload.get("unresolved_bindings") or [],
        }
    )
    feature_index: dict = getattr(ctx, "_feature_index", {}) or {}
    if isinstance(receipt, dict):
        for binding in receipt.get("bindings") or []:
            if not isinstance(binding, dict):
                continue
            if binding.get("evidence_kind"):
                continue
            binding["evidence_kind"] = infer_evidence_kind(
                feature_id=top_candidate_feature_id(binding),
                status=binding.get("status"),
                feature_index=feature_index,
            )
    return receipt


def run_ask(
    reasoner: Reasoner,
    *,
    ctx: ToolContext,
    tool_history: GroundToolHistory,
    expected_anchors: list[str],
    sam_concept_union: list[str] | None,
    rid_tag: str,
    transcript: list[dict],
) -> AskResult:
    """Ask for the tour plan and validate it until it is accepted.

    Raises :class:`ReasonerDropped` when the reply is not an object, when
    no question or no observation survives once the grounding repairs are
    spent, or after :data:`MAX_ASK_TRANSIENT` transient errors in a row.
    """
    reasoner.append_user(
        build_tour_plan_packet(
            expected_anchors=list(expected_anchors),
            grounded_feature_ids=tool_history.grounded_feature_ids(),
            sam_concept_union=list(sam_concept_union or []),
        )
    )
    transient_failures = 0
    grounding_repairs = 0
    while True:
        try:
            payload = reasoner.step_structured(
                SUBMIT_TOUR_PLAN_SCHEMA,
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
                transcript=transcript,
                phase="tour_plan",
            )
            continue

        if not isinstance(payload, dict):
            raise ReasonerDropped("ask_returned_non_dict")
        grounded_fids = set(tool_history.grounded_feature_ids())
        checked = _validate(
            payload, grounded_fids=grounded_fids, rid_tag=rid_tag, transcript=transcript
        )
        findings = ask_grounding_findings(
            question_drops=checked.question_drops,
            observation_drops=checked.observation_drops,
            grounded_fids=grounded_fids,
        )
        tour_empty = not checked.valid_leaf_ids or not checked.observations
        if findings and tour_empty and grounding_repairs < MAX_ASK_GROUNDING_REPAIR:
            grounding_repairs += 1
            commit_repair(reasoner=reasoner, policy=ASK_GROUNDING_POLICY, findings=findings)
            continue

        if not checked.valid_leaf_ids:
            raise ReasonerDropped(
                f"stage2b_no_valid_leaf_questions: raw={checked.n_raw_questions} "
                f"drops={[d.get('reason') for d in checked.question_drops]}"
            )
        if not checked.observations:
            raise ReasonerDropped(
                f"stage2b_no_clean_observations: raw={checked.n_raw_observations} "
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

    receipt = _receipt(payload, ctx)
    transcript.append({"stage": "tools", "kind": "receipt_commit", "receipt": receipt})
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
