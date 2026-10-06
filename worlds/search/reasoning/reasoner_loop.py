"""Run one reasoner through the paper's three stages: Interpret, Ground, Ask.

The cross-reasoner concept union (deterministic class-string dedup; no
pre-flight SAM pass) happens between Interpret and Ground in the compiler,
so this module exposes two entry points:

  - ``run_interpret``: build the reasoner, hand it the intel packet, capture
    a one-shot structured plan. Returns the Interpret plan dict and the
    live reasoner context.
  - ``run_ground_and_ask``: take the same reasoner, hand it the tools
    packet, iterate Ground (read-only queries against the one
    provenance-tagged world-state graph) until the reasoner signals
    ``done_querying``, then run Ask: one structured-output tour-plan commit
    (its bindings, question forest and observations) that the
    deterministic validators accept. Returns the tour plan, its receipt,
    and the full transcript.

There is no LLM critic. Interpret is one structured-output call. Ground
iterates tools until ``done_querying``; Ask then emits the tour plan as a
schema-enforced JSON reply.

The compiler-side glue:

    from worlds.search.reasoning.reasoner_loop import (
        run_interpret, run_ground_and_ask,
    )

    interpreted = run_interpret(...)                    # N times in parallel
    # ... compiler unions interpreted.plan["sam_concepts"] across reasoners,
    #     runs SAM 3.1 once, upserts detections into the one
    #     world-state graph each reasoner ctx shares ...
    plan = run_ground_and_ask(interpreted, ctx=ctx, ...)  # N times in parallel
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any as _Any

import httpx

from worlds.search.reasoning.repair_turns import (
    ASK_GROUNDING_POLICY,
    GROUND_EMPTY_POLICY,
    GROUND_INVALID_TOOL_POLICY,
    GROUND_NUDGE_POLICY,
    GROUND_PROSE_POLICY,
    GROUND_TEXT_TURN_FINDINGS,
    STOP_EMPTY_FINDINGS,
    STOP_EMPTY_POLICY,
    ask_grounding_findings,
    commit_record_evidence_repair,
    commit_repair,
    ground_empty_findings,
    ground_nudge_findings,
    ground_prose_findings,
    leader_invalid_findings,
    missing_leader_or_rationale_findings,
    prose_call_hits,
)

# Transient LLM-side errors. Treated as retry rounds rather than
# reasoner kills:
#   - HTTPStatusError: the serve returned a non-2xx (typically 400 from
#     the grammar refusing a malformed args envelope, or 429 backpressure).
#   - ConnectError / ReadError / ReadTimeout: tunnel flap, SSH drop,
#     LLM worker restart. Retrying after a short backoff lets the
#     reasoner recover instead of marking it unresolved.
_RETRIABLE_LLM_ERRORS: tuple[type[BaseException], ...] = (
    httpx.HTTPStatusError,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
    # ValueError covers ``step_structured`` raising when the response
    # is empty or non-JSON. Most often this is a grammar /
    # reasoning-parser interaction on the serve (the parser
    # mis-splits reasoning_content from content and the visible
    # channel contains fragments of the model's <think> drafts);
    # a fresh generation usually sticks.
    ValueError,
)


_QUESTION_ATTRIBUTE_AXES = {
    "colour",
    "class",
    "spatial_relation",
    "material",
    "street_membership",
    "height",
    "shape",
    "other",
}
_QUESTION_COMPOSITION_RULES = {"AND", "OR", "WEIGHTED_AND"}

# LLM-visible mid-mission follow-on operator-intel turn. Built on a live
# path (the compiler forwards ``delta_intel`` here); ``{delta_intel}`` is
# the only interpolated field. Kept as a module-level constant so the
# static prose is frozen wholesale by the prompt-freeze guard (T1).
_FOLLOW_ON_INTEL_TEMPLATE = (
    "FOLLOW-ON OPERATOR INTEL (new report, mid-mission):\n"
    "{delta_intel}\n\n"
    "This is an update to the same search, not a new mission. "
    "Fold it into what you already established. Re-query the "
    "world-state graph as needed (it now carries anything seen "
    "in flight), resolve what this clarifies, answer or revise "
    "the questions you raised earlier, and raise new ones if the "
    "update demands them. You will then re-commit a tour plan "
    "covering the updated belief."
)



# ---------------------------------------------------------------------------
# Shared reasoner scaffolding -- arg coercion, question-tree validation,
# observation-payload cleaning, dispatch/tool-history bookkeeping
# (feeds all three stages below)
# ---------------------------------------------------------------------------
def _coerce_array_arg(raw: _Any) -> list:
    """Defensively coerce an LLM-emitted ``observations`` / ``questions``
    array argument back to a Python list.

    xgrammar's strict-json-schema decoder occasionally accepts a JSON
    array encoded as a JSON STRING (the model emits
    ``"observations": "[{...}, {...}]"`` instead of
    ``"observations": [{...}, {...}]``). The wrapper helps recover from
    that drift before the per-entry validator runs; without it, the
    cleaner iterates the string character-by-character and reports
    every char as a non-dict entry.

    Accepted inputs:
      - ``list``: returned as-is.
      - ``str``: attempt ``json.loads``; if the result is a list,
        return it; if the result is a single dict, wrap in a one-list;
        otherwise fall through to empty.
      - ``dict``: wrap in a single-element list (treats the single
        emitted object as a one-element array).
      - anything else: empty list.
    """
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
        return []
    if isinstance(raw, dict):
        return [raw]
    return []


def _validate_question_tree(
    raw: list,
    *,
    grounded_fids: set[str],
    rid_tag: str,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Post-validate the reasoner's ``questions`` forest.

    Returns ``(clean_questions, drop_records, id_remap)``. ``id_remap``
    maps each node's reasoner-authored id to the orchestrator-prefixed
    form (``{rid_tag}::{id}``) used downstream. ``clean_questions``
    carries the same nodes with both ``id`` and ``parent_id``
    rewritten through the remap. The validator enforces:

      - every node has a non-empty ``id``, ``kind``, ``text``;
      - every non-null ``parent_id`` references a sibling node;
      - the forest is cycle-free (no node is its own ancestor);
      - ``kind=leaf`` nodes have a ``referent_fid`` in
        ``grounded_fids`` and an ``attribute_axis`` from the closed
        enum; ``expected_sam_classes`` is coerced to a clean string
        list (empty is allowed); ``composition_rule`` and
        ``children_weights`` are null;
      - ``kind=composition`` nodes have ``composition_rule`` in
        {AND, OR, WEIGHTED_AND}, ``referent_fid`` null,
        ``expected_sam_classes`` empty, and at least one child
        referencing this node. ``children_weights`` is required for
        ``WEIGHTED_AND`` (non-negative numbers keyed by child ids).

    Nodes that fail per-node checks land in ``drops`` and the rest of
    the forest continues. Cycles drop every node on the cycle. The
    caller drops the whole reasoner when ``clean_questions`` is
    empty.
    """
    drops: list[dict] = []
    raw = _coerce_array_arg(raw)
    if not raw:
        return [], drops, {}

    # Pass 1: per-node well-formedness + id collation.
    nodes_by_id: dict[str, dict] = {}
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            drops.append({"index": idx, "reason": "non_dict_entry", "entry": entry})
            continue
        nid_raw = entry.get("id")
        if not isinstance(nid_raw, str) or not nid_raw.strip():
            drops.append({"index": idx, "reason": "missing_id", "entry": entry})
            continue
        nid = nid_raw.strip()
        if nid in nodes_by_id:
            drops.append({"index": idx, "reason": "duplicate_id", "id": nid})
            continue
        kind = entry.get("kind")
        if kind not in ("leaf", "composition"):
            drops.append({"index": idx, "reason": "invalid_kind", "id": nid})
            continue
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            drops.append({"index": idx, "reason": "missing_text", "id": nid})
            continue
        nodes_by_id[nid] = dict(entry)

    # Pass 2: parent_id resolution. Accept both null and "" (empty
    # string sentinel) as root markers; xgrammar emits the sentinel
    # when the schema requires non-nullable strings.
    valid_ids = set(nodes_by_id.keys())
    for nid in list(nodes_by_id.keys()):
        node = nodes_by_id[nid]
        parent_raw = node.get("parent_id")
        if isinstance(parent_raw, str):
            parent = parent_raw.strip()
            if not parent or parent.lower() == "null":
                node["parent_id"] = None
            elif parent not in valid_ids:
                drops.append(
                    {
                        "id": nid,
                        "reason": "parent_id_unresolved",
                        "parent_id": parent,
                    }
                )
                del nodes_by_id[nid]
            else:
                node["parent_id"] = parent
        else:
            node["parent_id"] = None

    # Pass 3: cycle detection. Walk each node up via parent_id; if we
    # revisit a node, drop every node on the offending chain.
    valid_ids = set(nodes_by_id.keys())
    for nid in list(nodes_by_id.keys()):
        if nid not in nodes_by_id:
            continue
        chain: list[str] = []
        seen: set[str] = set()
        cur: str | None = nid
        while cur is not None:
            if cur in seen:
                for victim in chain:
                    drops.append({"id": victim, "reason": "cycle_in_forest"})
                    nodes_by_id.pop(victim, None)
                break
            if cur not in nodes_by_id:
                break
            seen.add(cur)
            chain.append(cur)
            parent = nodes_by_id[cur].get("parent_id")
            cur = parent if isinstance(parent, str) else None

    # Pass 4: kind-specific invariants.
    children_of: dict[str, list[str]] = {nid: [] for nid in nodes_by_id}
    for nid, node in nodes_by_id.items():
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent in children_of:
            children_of[parent].append(nid)

    for nid in list(nodes_by_id.keys()):
        node = nodes_by_id[nid]
        kind = node["kind"]
        if kind == "leaf":
            ref_raw = node.get("referent_fid")
            ref = ref_raw.strip() if isinstance(ref_raw, str) else ""
            if not ref:
                drops.append({"id": nid, "reason": "leaf_missing_referent_fid"})
                del nodes_by_id[nid]
                continue
            if ref not in grounded_fids:
                drops.append(
                    {
                        "id": nid,
                        "reason": "leaf_referent_fid_not_grounded",
                        "referent_fid": ref,
                    }
                )
                del nodes_by_id[nid]
                continue
            axis_raw = node.get("attribute_axis")
            axis = (
                axis_raw.strip()
                if isinstance(axis_raw, str) and axis_raw.strip()
                else "other"
            )
            if axis == "none" or axis not in _QUESTION_ATTRIBUTE_AXES:
                axis = "other"
            expected = [
                str(c).strip()
                for c in (node.get("expected_sam_classes") or [])
                if isinstance(c, str) and c.strip()
            ]
            # ``objects_to_mask`` is the catalogue-id set the MLLM examiner
            # renders as polygon outlines for this leaf. Always include
            # the referent itself; filter the rest to grounded fids and
            # log any unresolved ids as a per-leaf diag (no leaf drop).
            mask_raw = node.get("objects_to_mask") or []
            mask_in: list[str] = []
            if isinstance(mask_raw, list):
                for m in mask_raw:
                    if isinstance(m, str) and m.strip():
                        mask_in.append(m.strip())
            mask_clean: list[str] = []
            mask_seen: set[str] = set()
            if ref not in mask_seen:
                mask_clean.append(ref)
                mask_seen.add(ref)
            for m in mask_in:
                if m in mask_seen:
                    continue
                if m not in grounded_fids:
                    drops.append(
                        {
                            "id": nid,
                            "reason": "objects_to_mask_unresolved",
                            "fid": m,
                        }
                    )
                    continue
                mask_clean.append(m)
                mask_seen.add(m)
            node["referent_fid"] = ref
            node["objects_to_mask"] = mask_clean
            node["attribute_axis"] = axis
            node["expected_sam_classes"] = expected
            # Leaves carry sentinels for the composition-only fields;
            # downstream consumers treat None and the sentinel forms
            # equivalently.
            node["composition_rule"] = None
            node["children_weights"] = None
        else:  # composition
            rule_raw = node.get("composition_rule")
            rule = rule_raw.strip().upper() if isinstance(rule_raw, str) else ""
            if rule in {"NONE", ""} or rule not in _QUESTION_COMPOSITION_RULES:
                drops.append(
                    {
                        "id": nid,
                        "reason": "composition_missing_or_invalid_rule",
                        "composition_rule": rule_raw,
                    }
                )
                del nodes_by_id[nid]
                continue
            weights_raw = node.get("children_weights")
            weights: dict[str, float] | None = None
            if isinstance(weights_raw, dict) and weights_raw:
                cleaned: dict[str, float] = {}
                for k, v in weights_raw.items():
                    if not isinstance(k, str):
                        continue
                    try:
                        w = float(v)
                    except (TypeError, ValueError):
                        continue
                    if w < 0.0:
                        continue
                    cleaned[k] = w
                weights = cleaned or None
            if rule == "WEIGHTED_AND" and not weights:
                drops.append(
                    {
                        "id": nid,
                        "reason": "weighted_and_missing_children_weights",
                    }
                )
                del nodes_by_id[nid]
                continue
            node["composition_rule"] = rule
            node["children_weights"] = weights
            # Compositions carry sentinels for the leaf-only fields;
            # downstream consumers treat None and the sentinel forms
            # equivalently.
            node["referent_fid"] = None
            node["objects_to_mask"] = []
            node["attribute_axis"] = None
            node["expected_sam_classes"] = []

    # Pass 5: composition nodes must have at least one child.
    children_of = {nid: [] for nid in nodes_by_id}
    for nid, node in nodes_by_id.items():
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent in children_of:
            children_of[parent].append(nid)
    for nid in list(nodes_by_id.keys()):
        node = nodes_by_id[nid]
        if node["kind"] == "composition" and not children_of.get(nid):
            drops.append({"id": nid, "reason": "composition_no_children"})
            del nodes_by_id[nid]

    # Pass 6: surviving parent links must still resolve (a child whose
    # parent was just removed becomes a root rather than an orphan).
    valid_ids = set(nodes_by_id.keys())
    for node in nodes_by_id.values():
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent not in valid_ids:
            node["parent_id"] = None

    # Pass 7: namespace every id with the reasoner tag.
    prefix = f"{rid_tag}::"
    id_remap: dict[str, str] = {nid: f"{prefix}{nid}" for nid in nodes_by_id}
    clean: list[dict] = []
    for nid, node in nodes_by_id.items():
        out = dict(node)
        out["id"] = id_remap[nid]
        parent = out.get("parent_id")
        out["parent_id"] = id_remap.get(parent) if isinstance(parent, str) else None
        if isinstance(out.get("children_weights"), dict):
            out["children_weights"] = {
                id_remap.get(cid, cid): w for cid, w in out["children_weights"].items()
            }
        clean.append(out)

    if drops:
        log.warning(
            "%s question-tree validator dropped %d nodes: %s",
            rid_tag,
            len(drops),
            [d.get("reason") for d in drops],
        )
    return clean, drops, id_remap


def _clean_observations_payload(
    raw: list,
    *,
    grounded_fids: set[str],
    valid_leaf_ids: set[str],
    id_remap: dict[str, str],
    rid_tag: str,
) -> tuple[list[dict], list[dict]]:
    """Post-validate the reasoner's ``observations`` array.

    xgrammar pins JSON shape but not semantic content, so a Python
    pass after the structured-output commit enforces invariants the
    downstream resolver depends on.

    Each observation's ``question_ids`` is rewritten through
    ``id_remap`` (reasoner-local ids -> reasoner-prefixed ids) and
    intersected with ``valid_leaf_ids`` (leaves that survived the
    tree validator). Observations whose ``question_ids`` is empty
    after that join drop. Returns ``(clean_observations,
    drop_records)``; both land on the transcript.
    """
    clean: list[dict] = []
    drops: list[dict] = []
    raw = _coerce_array_arg(raw)
    if not raw:
        return clean, drops
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            drops.append({"index": idx, "reason": "non_dict_entry", "entry": entry})
            continue
        target_fid_raw = entry.get("target_fid")
        target_fid: str | None = None
        if isinstance(target_fid_raw, str):
            tf = target_fid_raw.strip()
            if tf and tf.lower() != "null":
                target_fid = tf
        target_pose_raw = entry.get("target_pose")
        target_pose: list[float] | None = None
        if isinstance(target_pose_raw, (list, tuple)) and len(target_pose_raw) == 2:
            try:
                target_pose = [
                    float(target_pose_raw[0]),
                    float(target_pose_raw[1]),
                ]
            except (TypeError, ValueError):
                target_pose = None
        if target_fid is None and target_pose is None:
            drops.append(
                {
                    "index": idx,
                    "reason": "both_target_fid_and_target_pose_null",
                    "entry": entry,
                }
            )
            continue
        if target_fid is not None and target_fid not in grounded_fids:
            drops.append(
                {
                    "index": idx,
                    "reason": "target_fid_not_grounded",
                    "target_fid": target_fid,
                    "entry": entry,
                }
            )
            continue
        raw_ids = entry.get("question_ids") or []
        question_ids: list[str] = []
        if isinstance(raw_ids, list):
            seen: set[str] = set()
            for qid_raw in raw_ids:
                if not isinstance(qid_raw, str):
                    continue
                qid = qid_raw.strip()
                if not qid:
                    continue
                remapped = id_remap.get(qid, qid)
                if remapped not in valid_leaf_ids:
                    continue
                if remapped in seen:
                    continue
                seen.add(remapped)
                question_ids.append(remapped)
        if not question_ids:
            drops.append({"index": idx, "reason": "empty_question_ids", "entry": entry})
            continue
        priority_raw = entry.get("priority")
        if priority_raw is None:
            priority = 0.5
        else:
            try:
                priority = float(priority_raw)
            except (TypeError, ValueError):
                priority = 0.5
        priority = max(0.0, min(1.0, priority))
        intel_target = str(entry.get("intel_target") or "").strip()
        clean.append(
            {
                "target_fid": target_fid,
                "target_pose": target_pose,
                "question_ids": question_ids,
                "priority": priority,
                "intel_target": intel_target,
            }
        )
    if drops:
        log.warning(
            "%s observation cleaner dropped %d/%d entries: %s",
            rid_tag,
            len(drops),
            len(raw),
            [d["reason"] for d in drops],
        )
    return clean, drops


def _summarise_exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.packets import (
    DONE_QUERYING_TOOL,
    RECORD_EVIDENCE_TOOL,
    INTERPRET_PLAN_SCHEMA,
    SUBMIT_TOUR_PLAN_SCHEMA,
    build_intel_packet,
    build_tools_packet,
    build_tour_plan_packet,
    combine_split_bindings,
    infer_evidence_kind,
    top_candidate_feature_id,
)
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.tool_dispatch import (
    DispatchHistory,
    GroundToolHistory,
    dispatch_tool_calls,
)
from worlds.search.reasoning.errors import is_transient_infra

log = logging.getLogger(__name__)


# Ground has a *safety* cap (``MAX_GROUND_TOOL_TURNS``) that exists
# only to prevent a wedged reasoner from looping forever. The intended
# transition out of Ground is ``done_querying`` from the reasoner; the
# packet pushes hard on judicious tool use so the model commits the
# sentinel as soon as it has grounded every anchor. The cap is set
# high enough that a normal flow never hits it.
#
# A soft nudge fires at ``GROUND_NUDGE_AT_TURN`` to remind the reasoner
# the sentinel exists when it has already issued many queries; this
# is how we get the model to commit without the cap doing the work.

MAX_GROUND_TOOL_TURNS: int = 60
GROUND_NUDGE_AT_TURN: int = 12
MAX_EMPTY_RESPONSES: int = 3


@dataclass
class InterpretOutput:
    """What Interpret returns. Holds the live reasoner for Ground and Ask."""

    plan: dict
    reasoner: Reasoner
    instruction: str
    transcript: list[dict] = field(default_factory=list)


class ReasonerDropped(Exception):
    """Raised by the orchestrator to drop a reasoner mid-stage.

    ``reason`` is a structured short string
    (``<failure_kind>:<detail>``) recorded into the run log and
    surfaced into the failed-reasoner dict so the broken filter and
    fusion code can account for the missing slot.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _expected_anchor_names(plan: dict) -> list[str]:
    """Names the tour-plan receipt is expected to cover.

    ``target_noun`` first, then every ``anchors[*].name_or_concept``,
    then every ``sam_concepts[*].class`` whose ``role == "anchor"``.
    De-duplicated and stripped. Used by the tour-plan receipt prompt to
    quote anchor names back to the reasoner, AND by the timeout fallback
    to synthesise a fully-unresolved receipt.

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
    # Promote sam_concepts with role="anchor" to first-class required
    # bindings. These are operator-named visual concepts the reasoner
    # must ground (or honestly mark unresolved); never just ignored.
    for sc in (plan or {}).get("sam_concepts") or []:
        if not isinstance(sc, dict):
            continue
        if str(sc.get("role") or "").strip().lower() != "anchor":
            continue
        cls = str(sc.get("class") or "").strip()
        if cls and cls not in out:
            out.append(cls)
    return out


# ---------------------------------------------------------------------------
# Interpret (one-shot structured plan)
# ---------------------------------------------------------------------------
def run_interpret(
    *,
    instruction: str,
    tile_summary: str,
    vllm_url: str,
    reasoner_model: str,
    api_key: str = "EMPTY",
    seed: int | None = None,
    reasoner_index: int | None = None,
    evidence_brief: str = "",
    sensor_description: str = "",
    cancel_event: threading.Event | None = None,
) -> InterpretOutput:
    """Run Interpret as one thinking + structured-output call.

    The reasoner reasons inside ``<think>...</think>`` over the operator
    instruction + tile summary + any prior-turn evidence, then commits
    an ``INTERPRET_PLAN_SCHEMA``-shaped JSON object after ``</think>``.
    xgrammar enforces the schema on the post-``</think>`` span.

    Returns the plan dict and the live reasoner. ``reasoner.step_structured``
    raises on empty / non-JSON content; the compiler catches that and
    counts the reasoner as a failed parse.
    """
    reasoner = Reasoner(
        vllm_url=vllm_url,
        model=reasoner_model,
        api_key=api_key,
        seed=seed,
        reasoner_index=reasoner_index,
        sensor_description=sensor_description,
        cancel_event=cancel_event,
    )

    packet = build_intel_packet(
        instruction,
        tile_summary,
        evidence_brief=evidence_brief,
    )
    reasoner.append_user(packet)

    plan = reasoner.step_structured(INTERPRET_PLAN_SCHEMA, schema_name="stage1_plan")

    transcript: list[dict] = [
        {"stage": "intel", "round": 0, "kind": "plan", "plan": plan},
    ]

    return InterpretOutput(
        plan=plan,
        reasoner=reasoner,
        instruction=instruction,
        transcript=transcript,
    )


# ---------------------------------------------------------------------------
# Ground and Ask (query loop -> tour-plan commit)
# ---------------------------------------------------------------------------
def run_ground_and_ask(
    interpreted: InterpretOutput,
    *,
    ctx: ToolContext,
    reasoner_id: int | None = None,
    cancel_event: threading.Event | None = None,
    sam_concept_union: list[str] | None = None,
    delta_intel: str | None = None,
) -> dict:
    """Run Ground and Ask (tools + tour plan).

    ``ctx`` is the per-reasoner tool context over the one world-state
    graph (prebake seed plus any in-flight detections the SAM pass
    upserted), so ``search_features`` / ``get_feature_context`` return
    the provenance-tagged surface the reasoner queries.

    When ``delta_intel`` is set this is a follow-on operator turn: the
    reasoner is the live persistent agent from a prior compile and already
    carries that turn's full transcript, so the new intel is appended as
    a continuation before the Ground tools packet. The reasoner is free to
    re-query the (now evidence-enriched) graph, resolve what it can,
    answer earlier questions, raise new ones, and re-commit a tour plan
    that reflects both turns. Single-turn calls leave ``delta_intel`` None.

    Returns a dict carrying ``transcript``, ``tour_plan_receipt`` (the
    last accepted submit_resolution_receipt payload, or ``None``),
    ``tour_plan_observations``, ``questions``, ``reasoner`` (the live
    persistent agent), and ``dropped`` / ``dropped_reason`` (set when
    the orchestrator escalation drops the reasoner mid-stage; the
    compiler treats a dropped reasoner as a failed slot in the
    ensemble).
    """
    reasoner = interpreted.reasoner
    # Refresh the reasoner's per-slot cancel hook for this Ground and Ask race.
    # The Interpret race owned an earlier event that is now done with;
    # the persistent reasoner instance carries forward across stages, so
    # we rebind it to the fresh slot event the Ground and Ask race issued.
    reasoner.cancel_event = cancel_event
    transcript = list(interpreted.transcript)
    rid_tag = f"r{reasoner_id}" if reasoner_id is not None else "h?"
    tool_history = GroundToolHistory()
    ground_dispatch = DispatchHistory()

    expected_anchors = _expected_anchor_names(interpreted.plan)

    # Resolution receipt; populated either by the Ask
    # structured-output call or, if the reasoner stalls, by the
    # synthesised all-unresolved fallback. Declared before the try
    # so the ReasonerDropped path can surface whatever was captured.
    receipt_payload: dict | None = None

    try:
        # --------------------------------------------------------------
        # Ground: QUERIES
        # --------------------------------------------------------------
        # Read-only world-state queries iterate until the reasoner signals
        # ``done_querying``. The signal is an explicit no-arg tool
        # call rather than an empty turn so the model's "ran out of <think>
        # budget" empty-content failure mode does not get confused with
        # deliberate completion.
        log.info(
            "%s ground begin (anchors=%d)",
            rid_tag,
            len(expected_anchors),
        )
        ground_t0 = time.monotonic()
        ground_tool_turns = 0

        if delta_intel and delta_intel.strip():
            reasoner.append_user(
                _FOLLOW_ON_INTEL_TEMPLATE.format(delta_intel=delta_intel.strip())
            )
            transcript.append(
                {
                    "stage": "tools",
                    "kind": "follow_on_intel",
                    "intel": delta_intel.strip(),
                }
            )

        reasoner.append_user(build_tools_packet())

        # Sentinel sets a flag the loop reads after the dispatch batch.
        # Wrapping in a list lets the closure mutate the slot.
        done_signal: list[bool] = [False]
        nudged: bool = False

        def _capture_done_querying(args: dict) -> dict:
            del args  # no params; named for symmetry with extra_dispatch
            done_signal[0] = True
            return {"acknowledged": True}

        ground_extra = {"done_querying": _capture_done_querying}
        ground_tools = OPENAI_GRAPH_TOOLS + [DONE_QUERYING_TOOL]

        empty_response_count = 0
        ground_transient_failures = 0
        # A transient httpx error during Ground should not kill the
        # reasoner. Bound retries so a wedged serve does not loop forever.
        # Race-level deadline (ground_and_ask_deadline_s, default 900s) is the
        # real wall-clock bound; keep this generous so transport flaps
        # do not drop a reasoner prematurely.
        MAX_GROUND_TRANSIENT = 12

        while True:
            if ground_tool_turns >= MAX_GROUND_TOOL_TURNS:
                log.info(
                    "%s ground cap reached after %d tool turns; "
                    "transitioning to receipt commit",
                    rid_tag,
                    ground_tool_turns,
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "ground_cap_reached",
                        "turns": ground_tool_turns,
                    }
                )
                break

            try:
                result = reasoner.step_tools(ground_tools, tool_choice="auto")
            except _RETRIABLE_LLM_ERRORS as exc:
                ground_transient_failures += 1
                log.warning(
                    "%s ground transient LLM error %d/%d: %s",
                    rid_tag,
                    ground_transient_failures,
                    MAX_GROUND_TRANSIENT,
                    _summarise_exc(exc),
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "transient_error",
                        "attempt": ground_transient_failures,
                        "error": _summarise_exc(exc),
                    }
                )
                if ground_transient_failures >= MAX_GROUND_TRANSIENT:
                    raise ReasonerDropped(
                        f"ground_transient_failures: {_summarise_exc(exc)}"
                    ) from exc
                time.sleep(min(15.0, 1.0 + 2.0 * ground_transient_failures))
                continue

            ground_transient_failures = 0

            if result["kind"] == "tool_call":
                events, _ = dispatch_tool_calls(
                    reasoner,
                    result["tool_calls"],
                    ctx,
                    extra_dispatch=ground_extra,
                    history=tool_history,
                    dispatch_history=ground_dispatch,
                    terminal_tool_names=frozenset({"done_querying"}),
                )
                ground_tool_turns += 1
                empty_response_count = 0
                transcript.append(
                    {"stage": "tools", "kind": "tool_calls", "events": events}
                )
                if done_signal[0]:
                    log.info(
                        "%s ground done_querying after %d tool turns (%dms)",
                        rid_tag,
                        ground_tool_turns,
                        int((time.monotonic() - ground_t0) * 1000),
                    )
                    break
                # Soft nudge: when the reasoner has issued many queries
                # without committing, remind it the sentinel exists.
                # Fires once per reasoner. The aim is to get the
                # model to commit ``done_querying`` rather than have
                # the hard cap force the transition.
                if not nudged and ground_tool_turns >= GROUND_NUDGE_AT_TURN:
                    commit_repair(
                        reasoner=reasoner,
                        policy=GROUND_NUDGE_POLICY,
                        findings=ground_nudge_findings(
                            ground_tool_turns, tool_history.grounded_feature_ids()
                        ),
                    )
                    nudged = True
                continue

            # Text turn (no tool call this step). Empty content is
            # almost always the model burning <think> budget; repair the
            # protocol miss but keep iterating until the reasoner commits
            # a real tool call (or done_querying).
            text = (result.get("content") or "").strip()
            if not text:
                empty_response_count += 1
                commit_repair(
                    reasoner=reasoner,
                    policy=GROUND_EMPTY_POLICY,
                    findings=ground_empty_findings(tool_history.grounded_feature_ids()),
                )
                if empty_response_count >= MAX_EMPTY_RESPONSES:
                    raise ReasonerDropped("ground_no_progress")
                continue
            empty_response_count = 0

            # Prose-as-call detection: post-</think> output names a
            # registered tool with a paren but did not actually emit a
            # tool_call envelope. Repair via the [Repair] channel.
            prose_hits = prose_call_hits(text, ground_tools)
            if prose_hits:
                commit_repair(
                    reasoner=reasoner,
                    policy=GROUND_PROSE_POLICY,
                    findings=ground_prose_findings(prose_hits),
                )
                continue

            commit_repair(
                reasoner=reasoner,
                policy=GROUND_INVALID_TOOL_POLICY,
                findings=GROUND_TEXT_TURN_FINDINGS,
            )

        # --------------------------------------------------------------
        # TOUR PLAN (structured-output commit)
        # --------------------------------------------------------------
        # Hand the reasoner a fresh prompt quoting back the anchor names it
        # must label, the feature ids it grounded, and the observations
        # rubric. The reply is one thinking + structured-output call
        # against SUBMIT_TOUR_PLAN_SCHEMA covering BOTH the receipt
        # (resolved / unresolved bindings) and the flat observations
        # list (target + questions). The reasoner reasons inside
        # ``<think>...</think>`` and commits the JSON after
        # ``</think>``; xgrammar enforces the schema on the
        # post-``</think>`` span. The planner places the poses
        # downstream.
        tour_plan_packet = build_tour_plan_packet(
            expected_anchors=list(expected_anchors),
            grounded_feature_ids=tool_history.grounded_feature_ids(),
            sam_concept_union=list(sam_concept_union or []),
        )
        reasoner.append_user(tour_plan_packet)
        receipt_payload: dict | None = None
        tour_plan_payload: dict | None = None

        # ``MAX_ASK_TRANSIENT`` covers HTTP-level retries (5xx, read
        # timeouts). ``MAX_ASK_GROUNDING_REPAIR`` covers semantic
        # validation: the reasoner authored leaves or observations that
        # reference feature ids it never grounded in Ground.
        # ``tool_choice="auto"`` + xgrammar enforces schema shape only,
        # not cross-field referential integrity, so the only way to
        # close that gap is to dispatch the receipt, detect the
        # mismatch, and ask the reasoner to re-emit the payload with the
        # offending ids explicitly named.
        MAX_ASK_TRANSIENT = 12  # see MAX_GROUND_TRANSIENT
        MAX_ASK_GROUNDING_REPAIR = ASK_GROUNDING_POLICY.max_attempts
        ask_transient = 0
        ask_grounding_repair = 0
        questions_payload: list[dict] = []
        question_drops: list[dict] = []
        question_id_remap: dict[str, str] = {}
        observations_payload: list[dict] = []
        observation_drops: list[dict] = []
        valid_leaf_ids: set[str] = set()
        raw_observations_payload: list = []
        raw_questions_payload: list = []
        grounded_fid_set: set[str] = set()
        while True:
            try:
                tour_plan_payload = reasoner.step_structured(
                    SUBMIT_TOUR_PLAN_SCHEMA,
                    schema_name="stage2_tour_plan",
                )
            except _RETRIABLE_LLM_ERRORS as exc:
                ask_transient += 1
                log.warning(
                    "%s ask transient LLM error %d/%d: %s",
                    rid_tag,
                    ask_transient,
                    MAX_ASK_TRANSIENT,
                    _summarise_exc(exc),
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "transient_error",
                        "phase": "tour_plan",
                        "attempt": ask_transient,
                        "error": _summarise_exc(exc),
                    }
                )
                if ask_transient >= MAX_ASK_TRANSIENT:
                    raise ReasonerDropped(
                        f"ask_transient_failures: {_summarise_exc(exc)}"
                    ) from exc
                time.sleep(min(15.0, 1.0 + 2.0 * ask_transient))
                continue

            # The tour-plan payload subsumes the receipt. Carry the
            # receipt-shaped slice (resolved + unresolved bindings) so the
            # downstream collapsers, prebake-snap, and candidate scorer
            # read one shape. The observations array lives alongside
            # under ``tour_plan_payload["observations"]`` and is handed to
            # the tour synthesizer at finalize time.
            if not isinstance(tour_plan_payload, dict):
                raise ReasonerDropped("ask_returned_non_dict")
            raw_observations_payload = _coerce_array_arg(
                tour_plan_payload.get("observations")
            )
            raw_questions_payload = _coerce_array_arg(
                tour_plan_payload.get("questions")
            )
            grounded_fid_set = set(tool_history.grounded_feature_ids())

            # Validate the Question forest before the observations, since
            # the observation cleaner needs the (reasoner-prefixed) leaf
            # id set to filter ``question_ids``. Drops land on the
            # transcript, which records the validator's degradation.
            (
                questions_payload,
                question_drops,
                question_id_remap,
            ) = _validate_question_tree(
                raw_questions_payload,
                grounded_fids=grounded_fid_set,
                rid_tag=rid_tag,
            )
            if question_drops:
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "question_tree_validator",
                        "drops": question_drops,
                        "raw_count": len(raw_questions_payload),
                        "clean_count": len(questions_payload),
                    }
                )
            valid_leaf_ids = {
                node["id"]
                for node in questions_payload
                if isinstance(node, dict) and node.get("kind") == "leaf"
            }

            observations_payload, observation_drops = _clean_observations_payload(
                raw_observations_payload,
                grounded_fids=grounded_fid_set,
                valid_leaf_ids=valid_leaf_ids,
                id_remap=question_id_remap,
                rid_tag=rid_tag,
            )
            if observation_drops:
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "observation_cleaner",
                        "drops": observation_drops,
                        "raw_count": len(raw_observations_payload),
                        "clean_count": len(observations_payload),
                    }
                )

            # Semantic grounding repair pass. If the reasoner referenced
            # feature ids it did not ground in Ground, OR left a
            # leaf's referent_fid empty, OR submitted an observation
            # with both target_fid and target_pose null, ask it to
            # re-emit. The grounded set is exactly
            # ``tool_history.grounded_feature_ids()``.
            findings = ask_grounding_findings(
                question_drops=question_drops,
                observation_drops=observation_drops,
                grounded_fids=grounded_fid_set,
            )
            tour_empty = not valid_leaf_ids or not observations_payload
            if (
                findings
                and tour_empty
                and ask_grounding_repair < MAX_ASK_GROUNDING_REPAIR
            ):
                ask_grounding_repair += 1
                commit_repair(
                    reasoner=reasoner, policy=ASK_GROUNDING_POLICY, findings=findings
                )
                continue

            if not valid_leaf_ids:
                raise ReasonerDropped(
                    f"stage2b_no_valid_leaf_questions: raw={len(raw_questions_payload)} "
                    f"drops={[d.get('reason') for d in question_drops]}"
                )
            if not observations_payload:
                raise ReasonerDropped(
                    f"stage2b_no_clean_observations: raw={len(raw_observations_payload)} "
                    f"drops={[d['reason'] for d in observation_drops]}"
                )
            break

        # Every leaf must be referenced by at least one observation;
        # the rubric and validator are stronger when the demand is
        # symmetric. Drop unreferenced leaves and propagate any
        # observation drops that cascade. The drop is silent (logged
        # only) because a partly-used tree is still useful.
        referenced_leaves: set[str] = set()
        for obs in observations_payload:
            for qid in obs.get("question_ids") or []:
                referenced_leaves.add(qid)
        if referenced_leaves != valid_leaf_ids:
            unused = sorted(valid_leaf_ids - referenced_leaves)
            if unused:
                log.info(
                    "%s question-tree: %d leaves unused by any observation: %s",
                    rid_tag,
                    len(unused),
                    unused,
                )
        receipt_payload = {
            "resolved_bindings": tour_plan_payload.get("resolved_bindings") or [],
            "unresolved_bindings": tour_plan_payload.get("unresolved_bindings") or [],
        }
        # Collapse the split-arrays receipt (resolved_bindings +
        # unresolved_bindings) into the single ``bindings`` list shape
        # downstream consumers (tour synthesizer, runtime per-stop
        # examiner) expect.
        receipt_payload = combine_split_bindings(receipt_payload)

        # Back-fill ``evidence_kind`` for any binding the reasoner committed
        # without it. The schema makes the field optional, so a binding
        # can arrive without one;
        # downstream packet shaping needs every binding to carry
        # a kind, so we infer one from feature_index when missing. With
        # multi-candidate resolved bindings, we pick the agent's
        # top-ranked candidate (candidates[0]) as the representative;
        # every candidate in one binding shares the same source_tier in
        # practice.
        feature_index_for_backfill: dict = getattr(ctx, "_feature_index", {}) or {}
        if isinstance(receipt_payload, dict):
            for binding in receipt_payload.get("bindings") or []:
                if not isinstance(binding, dict):
                    continue
                if binding.get("evidence_kind"):
                    continue
                rep_fid = top_candidate_feature_id(binding)
                binding["evidence_kind"] = infer_evidence_kind(
                    feature_id=rep_fid,
                    status=binding.get("status"),
                    feature_index=feature_index_for_backfill,
                )

        transcript.append(
            {
                "stage": "tools",
                "kind": "receipt_commit",
                "receipt": receipt_payload,
            }
        )
        log.info(
            "%s ask: tour plan committed (%d bindings)",
            rid_tag,
            len((receipt_payload or {}).get("bindings") or []),
        )

        return {
            "transcript": transcript,
            "reasoner_messages": list(reasoner.messages),
            "reasoner": reasoner,
            "tour_plan_receipt": receipt_payload,
            "tour_plan_observations": observations_payload,
            "questions": questions_payload,
            "dropped": False,
            "dropped_reason": None,
            "infra_fault": None,
        }

    except ReasonerDropped as drop:
        log.warning("%s dropped: %s", rid_tag, drop.reason)
        return {
            "transcript": transcript,
            "reasoner_messages": list(reasoner.messages),
            "reasoner": reasoner,
            "tour_plan_receipt": receipt_payload,
            "tour_plan_observations": [],
            "questions": [],
            "dropped": True,
            "dropped_reason": drop.reason,
            # The drop itself when the transport caused it (raised ``from``
            # the last transport error), so the compiler can tell an outage
            # from a Reasoner that failed on its own output.
            "infra_fault": drop if is_transient_infra(drop) else None,
        }




# ---------------------------------------------------------------------------
# Persistent reasoner per-stop rounds
# ---------------------------------------------------------------------------
#
# The ``Reasoner`` instance that ran Ground and Ask stays alive across the whole
# episode. At each tour-stop arrival the runtime hands it a
# stop_decision packet (rendered by
# ``packets.build_stop_decision_packet``) and one round of
# tool calls; ``advance_reasoner_one_round`` is that round.
# The reasoner can:
#
#   - fire ``search_features`` / ``get_feature_context`` to refresh
#     its understanding of the world-state graph,
#   - commit ``record_evidence`` (overwrite this reasoner's current
#     ranked candidate list),
#   - or carry on (text turn with no terminal; the prior candidate
#     list stays in place).
#
# Strict tool-call mode on the serve enforces the terminal schema, so the
# reasoner's tool_call envelope IS the structured payload. The candidate
# list is sanitised against the caller's grounded-fid set.


VERDICT_LEVELS = (
    "strongly_supports",
    "weakly_supports",
    "neutral",
    "weakly_contradicts",
    "strongly_contradicts",
)


@dataclass(frozen=True)
class QuestionVerdict:
    """One per-(candidate, leaf-question) judgment with its evidence.

    ``verdict`` is the 5-level ``VERDICT_LEVELS`` ordinal the
    ``record_evidence`` schema declares; ``evidence`` is a 1-2 sentence
    prose snippet citing the records that drove the verdict. The
    load-bearing field is the prose, not the ordinal alone.
    """

    question_id: str
    verdict: str
    evidence: str
    contributing_atomic_ids: tuple[str, ...] = ()
    contributing_sweep_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateBelief:
    """One ranked candidate from a record_evidence commit.

    ``rank=0`` is the reasoner's current best guess for this reasoner;
    higher ranks are progressively weaker alternatives. The reasoner MUST
    list every candidate it has been told about (tour-plan bindings and
    examiner-cited ``detected_*`` masks) so the judge sees the
    reasoner's full reasoning trace, not just the rank-0 winner.

    ``question_verdicts`` carries the reasoner's per-leaf judgment for
    THIS candidate with the evidence sentence backing each verdict.
    The end-of-tour judge reads cross-reasoner disagreement on
    these verdicts as the load-bearing signal: when two reasoners
    rank A above B for different predicate reasons, the per-question
    verdicts expose which predicate they disagree on.
    """

    target_fid: str
    rank: int
    prose_belief: str
    question_verdicts: tuple[QuestionVerdict, ...] = ()


@dataclass(frozen=True)
class RecordEvidenceReply:
    """Reasoner fired ``record_evidence``. Carries the reasoner's CURRENT
    leader plus zero-to-four ranked alternatives for this reasoner. It
    overwrites the prior list on ``_State.reasoner_candidates[rid]``;
    carry-on replies leave the prior list in place. The end-of-tour
    judge reads every alive reasoner's last list to pick a
    target.

    The schema split (leader required, alternatives optional) makes
    "no leader yet" structurally unrepresentable: a reasoner with no
    preferred candidate must carry_on instead of firing this terminal.
    ``candidates`` is a flat view (leader at index 0, alternatives
    after) for downstream consumers that expect an ordered list.
    """

    leader: CandidateBelief
    alternatives: tuple[CandidateBelief, ...]
    rationale: str
    kind: str = field(default="record_evidence", init=False)

    @property
    def candidates(self) -> tuple[CandidateBelief, ...]:
        """Flat ranked view: leader (rank 0) then alternatives in order."""
        return (self.leader, *self.alternatives)


@dataclass(frozen=True)
class CarryOnReply:
    """No terminal fired this round. The reasoner's current candidate
    list stays in place; the tour proceeds unchanged.

    ``lost_to_transport`` is set when the round ended because the serve's
    transient failures outlasted its retries, not because the Reasoner
    chose to carry on; the search loop counts those rounds on the row.
    ``note`` is free text for the record."""

    note: str = ""
    lost_to_transport: bool = False
    kind: str = field(default="carry_on", init=False)


AgentReply = RecordEvidenceReply | CarryOnReply


def _capture_terminal_factory() -> tuple[dict, dict]:
    """Build a (captured, extra_dispatch) pair for the per-stop terminal.

    ``captured`` is mutated by the dispatch callback; the caller reads
    it after the dispatch round to decide whether ``record_evidence``
    fired.
    """
    captured: dict = {"terminal": None, "args": None}

    def _capture_record_evidence(args: dict) -> dict:
        captured["terminal"] = "record_evidence"
        captured["args"] = args
        return {"acknowledged": True}

    return captured, {"record_evidence": _capture_record_evidence}


def _recover_drifted_qid(qid: str, valid_leaf_ids: set[str]) -> str | None:
    """Recover a verdict whose ``question_id`` drifted from the leaf the reasoner
    actually authored (e.g. authored ``h3::q_class``, cited ``h3::q_class_long``).

    The reasoner occasionally echoes a leaf id with an extra or missing trailing
    token. Returns the single valid leaf in the same ``r{i}::`` namespace whose
    base id is a token-boundary prefix of the cited base (or vice versa); None
    when zero or more than one match, so an ambiguous drift is still dropped.
    This is a general tolerance for reasoner id drift, not tied to any phrasing.
    """

    def _split(i: str) -> tuple[str, str]:
        ns, _, base = i.rpartition("::")
        return ns, base

    q_ns, q_base = _split(qid)

    def _tok_prefix(a: str, b: str) -> bool:
        return a.startswith(b + "_") or b.startswith(a + "_")

    cands = [
        vid
        for vid in valid_leaf_ids
        if _split(vid)[0] == q_ns and _tok_prefix(q_base, _split(vid)[1])
    ]
    return cands[0] if len(cands) == 1 else None


def advance_reasoner_one_round(
    *,
    reasoner: Reasoner,
    user_message: str,
    ctx: ToolContext,
    grounded_fids: set[str] | None = None,
    valid_leaf_ids: set[str] | None = None,
    max_tool_turns: int = 8,
    rid_tag: str = "h?",
) -> AgentReply:
    """One round of a persistent reasoner conversation.

    Appends ``user_message`` to the reasoner's conversation, then iterates
    ``reasoner.step_tools`` until one of:

      - ``record_evidence`` fires -> returns the typed
        :class:`RecordEvidenceReply`,
      - the reasoner emits a non-empty text turn with no tool calls ->
        returns :class:`CarryOnReply` (the reasoner's prior candidate
        list stays in place),
      - ``max_tool_turns`` is reached -> returns :class:`CarryOnReply`,
      - persistent transient LLM failures bound out -> returns
        :class:`CarryOnReply`.

    There is no per-stop lock and no tour-tail revise. The reasoner is
    immortal across stops: every alive reasoner's last
    ``record_evidence`` payload feeds the end-of-tour cross-reasoner
    judge. Carry-on leaves the prior candidate list untouched.
    """
    tool_history = GroundToolHistory()
    dispatch_history = DispatchHistory()
    grounded_fids = set(grounded_fids or [])
    valid_leaf_ids = set(valid_leaf_ids or [])

    reasoner.append_user(user_message)

    captured, extra_dispatch = _capture_terminal_factory()
    tools: list[dict] = list(OPENAI_GRAPH_TOOLS)
    tools.append(RECORD_EVIDENCE_TOOL)
    terminal_names: set[str] = {"record_evidence"}

    transient_failures = 0
    MAX_ROUND_TRANSIENT = 6
    empty_turns = 0
    MAX_ROUND_EMPTY = STOP_EMPTY_POLICY.max_attempts

    for _ in range(max_tool_turns):
        try:
            result = reasoner.step_tools(tools, tool_choice="auto")
        except _RETRIABLE_LLM_ERRORS as exc:
            transient_failures += 1
            log.warning(
                "%s stop_round transient LLM error %d/%d: %s",
                rid_tag,
                transient_failures,
                MAX_ROUND_TRANSIENT,
                _summarise_exc(exc),
            )
            if transient_failures >= MAX_ROUND_TRANSIENT:
                return CarryOnReply(
                    note=f"transient_failures: {_summarise_exc(exc)}",
                    lost_to_transport=True,
                )
            time.sleep(min(15.0, 0.5 + 2.0 * transient_failures))
            continue

        transient_failures = 0

        if result["kind"] == "tool_call":
            dispatch_tool_calls(
                reasoner,
                result["tool_calls"],
                ctx,
                extra_dispatch=extra_dispatch,
                history=tool_history,
                dispatch_history=dispatch_history,
                terminal_tool_names=frozenset(terminal_names),
            )
            terminal = captured.get("terminal")
            if terminal == "record_evidence":
                args = captured.get("args") or {}
                rationale = str(args.get("rationale") or "").strip()
                leader_raw = args.get("leader")
                alts_raw = args.get("alternatives") or []
                if not isinstance(alts_raw, list):
                    alts_raw = []

                grounded_summary = sorted(grounded_fids) if grounded_fids else []
                drops: list[dict] = []

                def _parse_one_candidate(
                    entry: dict, rank: int, role: str
                ) -> CandidateBelief | None:
                    """Sanitise one candidate dict against the grounded
                    set and the leaf-id set. Returns None and appends a
                    ``drops`` row when the entry must be rejected so the
                    demotion surfaces in runner.log.
                    """
                    fid = str(entry.get("target_fid") or "").strip()
                    if not fid:
                        drops.append({"reason": "empty_target_fid", "role": role})
                        return None
                    if grounded_fids and fid not in grounded_fids:
                        drops.append(
                            {
                                "target_fid": fid,
                                "reason": "not_grounded",
                                "role": role,
                            }
                        )
                        return None
                    prose = str(entry.get("prose_belief") or "").strip()
                    if not prose:
                        drops.append(
                            {
                                "target_fid": fid,
                                "reason": "empty_prose",
                                "role": role,
                            }
                        )
                        return None

                    raw_verdicts = entry.get("question_verdicts") or []
                    if not isinstance(raw_verdicts, list):
                        raw_verdicts = []
                    parsed_verdicts: list[QuestionVerdict] = []
                    for v in raw_verdicts:
                        if not isinstance(v, dict):
                            continue
                        qid = str(v.get("question_id") or "").strip()
                        if not qid:
                            continue
                        if valid_leaf_ids and qid not in valid_leaf_ids:
                            recovered = _recover_drifted_qid(qid, valid_leaf_ids)
                            if recovered is None:
                                drops.append(
                                    {
                                        "target_fid": fid,
                                        "question_id": qid,
                                        "reason": "verdict_qid_not_in_valid_leaves",
                                        "role": role,
                                    }
                                )
                                continue
                            qid = recovered
                        verdict_raw = str(v.get("verdict") or "").strip()
                        if verdict_raw not in VERDICT_LEVELS:
                            drops.append(
                                {
                                    "target_fid": fid,
                                    "question_id": qid,
                                    "reason": f"unrecognised_verdict:{verdict_raw!r}",
                                    "role": role,
                                }
                            )
                            continue
                        evidence = str(v.get("evidence") or "").strip()
                        if not evidence:
                            drops.append(
                                {
                                    "target_fid": fid,
                                    "question_id": qid,
                                    "reason": "empty_evidence",
                                    "role": role,
                                }
                            )
                            continue

                        def _clean_id_list(key: str) -> tuple[str, ...]:
                            raw_list = v.get(key) or []
                            if not isinstance(raw_list, list):
                                return ()
                            out: list[str] = []
                            for item in raw_list:
                                s = str(item or "").strip()
                                if s:
                                    out.append(s)
                            return tuple(out)

                        parsed_verdicts.append(
                            QuestionVerdict(
                                question_id=qid,
                                verdict=verdict_raw,
                                evidence=evidence,
                                contributing_atomic_ids=_clean_id_list(
                                    "contributing_atomic_ids"
                                ),
                                contributing_sweep_ids=_clean_id_list(
                                    "contributing_sweep_ids"
                                ),
                            )
                        )
                    return CandidateBelief(
                        target_fid=fid,
                        rank=rank,
                        prose_belief=prose,
                        question_verdicts=tuple(parsed_verdicts),
                    )

                # ``tool_choice="auto"`` engages no grammar enforcement on
                # tool arguments, so the reasoner can emit a
                # ``record_evidence`` envelope with missing or malformed
                # args (the tool parser extracts whatever XML parameters
                # it sees and serialises them verbatim).
                # Backstop both invariants (non-empty rationale, leader
                # object) before parsing. When the call is rejected,
                # revoke the dispatched assistant + tool turn pair from
                # the reasoner's history so the next ``step_tools`` does
                # not re-tokenise the demoted call; the next chat-
                # template render walks the history and would otherwise
                # keep seeing a tool call the framework already discarded.
                last = reasoner.messages[-1] if reasoner.messages else {}
                revoked_id = (
                    last.get("tool_call_id", "") if last.get("role") == "tool" else ""
                )
                if not rationale or not isinstance(leader_raw, dict):
                    log.warning(
                        "%s record_evidence demoted: reason=missing_leader_or_rationale "
                        "| has_leader=%s has_rationale=%s",
                        rid_tag,
                        isinstance(leader_raw, dict),
                        bool(rationale),
                    )
                    commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        findings=missing_leader_or_rationale_findings(
                            has_rationale=bool(rationale),
                            has_leader=isinstance(leader_raw, dict),
                            grounded=grounded_summary,
                        ),
                    )
                    captured["terminal"] = None
                    captured["args"] = None
                    continue

                leader = _parse_one_candidate(leader_raw, rank=0, role="leader")
                if leader is None:
                    log.warning(
                        "%s record_evidence demoted: reason=leader_invalid "
                        "| drops=%s grounded_set=%d fids",
                        rid_tag,
                        drops,
                        len(grounded_summary),
                    )
                    commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        findings=leader_invalid_findings(
                            drops=drops, grounded=grounded_summary
                        ),
                    )
                    # Retry within the same stop. The outer
                    # ``max_tool_turns`` loop owns the retry budget.
                    # If the cap is reached the loop falls through to
                    # ``CarryOnReply(max_tool_turns_capped)`` and the
                    # prior candidate list stays in place.
                    captured["terminal"] = None
                    captured["args"] = None
                    continue

                alternatives: list[CandidateBelief] = []
                for idx, entry in enumerate(alts_raw):
                    if not isinstance(entry, dict):
                        continue
                    cand = _parse_one_candidate(entry, rank=idx + 1, role="alternative")
                    if cand is not None:
                        alternatives.append(cand)

                if drops:
                    log.info(
                        "%s record_evidence alternative drops: %s | grounded_set=%d fids",
                        rid_tag,
                        drops,
                        len(grounded_summary),
                    )

                return RecordEvidenceReply(
                    leader=leader,
                    alternatives=tuple(alternatives),
                    rationale=rationale,
                )
            # Graph-tool calls only this turn; continue the loop.
            empty_turns = 0
            continue

        # Text turn (no tool calls). Non-empty text -> CarryOn.
        text = (result.get("content") or "").strip()
        if text:
            return CarryOnReply(note=text[:200])

        empty_turns += 1
        if empty_turns >= MAX_ROUND_EMPTY:
            return CarryOnReply(note="empty_turns_capped")
        commit_repair(
            reasoner=reasoner, policy=STOP_EMPTY_POLICY, findings=STOP_EMPTY_FINDINGS
        )

    return CarryOnReply(note="max_tool_turns_capped")
