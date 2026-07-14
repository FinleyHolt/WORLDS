"""Run one reasoner through the three-stage homework loop.

The cross-reasoner concept union (deterministic class-string dedup; no
pre-flight SAM pass) happens between stages 1 and 2 in the compiler, so
this module exposes two entry points:

  - ``run_stage1``: build the reasoner, hand it the intel packet, capture a
    one-shot structured plan. Returns the Stage-1 plan dict and the live
    reasoner context.
  - ``run_stages_2_3``: take the same reasoner, hand it the tools packet,
    iterate Stage 2a (read-only queries against the one
    provenance-tagged world-state graph) until the reasoner signals
    ``done_querying``, run the Stage-2b structured-output receipt
    commit, hand it the renderer packet, and accept the first render
    spec that passes the deterministic syntax validator. Returns the
    final render spec, the receipt, and the full transcript.

There is no LLM critic. Stage 1 is one structured-output call. Stage
2 iterates tools until ``done_querying`` (the grader weighs silly
query traces), then emits the tour plan as a schema-enforced JSON
reply.

The compiler-side glue:

    from worlds.search.parse_compile.reasoner_loop import (
        run_stage1, run_stages_2_3,
    )

    stage1 = run_stage1(...)                           # N times in parallel
    # ... compiler unions stage1.plan["sam_concepts"] across reasoners,
    #     runs SAM 3.1 once, upserts detections into the one
    #     world-state graph each reasoner ctx shares ...
    spec = run_stages_2_3(stage1, ctx=ctx, ...)        # N times in parallel
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any as _Any, Callable, Protocol

import httpx

from worlds.search.parse_compile.repair import (
    RepairFinding,
    RepairPolicy,
    log_repair_event,
    record_repair_transcript,
    render_repair_message,
)

# Transient LLM-side errors. Treated as retry rounds rather than
# reasoner kills:
#   - HTTPStatusError: vLLM returned a non-2xx (typically 400 from
#     xgrammar refusing a malformed args envelope, or 429 backpressure).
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
    # is empty or non-JSON. Most often this is a vLLM /
    # xgrammar / qwen3-reasoning-parser interaction (the parser
    # mis-splits reasoning_content from content and the visible
    # channel contains fragments of the model's <think> drafts);
    # a fresh generation usually sticks.
    ValueError,
)


_OBSERVATION_VIEW_INTENTS = {"top_down", "side", "any"}
_OBSERVATION_VIEW_FACES = {"north", "south", "east", "west", "principal", "any"}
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

_VIEW_SPEC_BANDS = {"top_down", "side", "any"}
_VIEW_SPEC_FACES = {"north", "south", "east", "west", "principal", "any"}
_VIEW_SPEC_SENTINEL: dict[str, _Any] = {
    "band": "any",
    "face": "any",
    "view_from_fid": "",
    "range_hint_m": 0.0,
}


def _normalise_view_spec(
    raw: _Any,
    *,
    kind: str,
    grounded_fids: set[str],
    nid: str,
) -> tuple[dict, list[dict]]:
    """Coerce a reasoner-authored ``view_spec`` into a clean dict.

    Compositions always carry the all-sentinel shape regardless of
    what the reasoner authored (compositions never drive pose). Leaves
    validate the four required fields and coerce malformed pieces to
    their sentinel values; ``view_from_fid`` is coerced to ``""`` when
    it does not resolve in ``grounded_fids``.

    Returns ``(view_spec, drops)``. Drops are diagnostic only — they
    log the coercion but do not drop the leaf.
    """
    drops: list[dict] = []
    if kind == "composition":
        return dict(_VIEW_SPEC_SENTINEL), drops
    spec: dict[str, _Any] = dict(_VIEW_SPEC_SENTINEL)
    if not isinstance(raw, dict):
        if raw is not None:
            drops.append({"id": nid, "reason": "view_spec_not_dict", "raw": raw})
        return spec, drops
    band_raw = raw.get("band")
    band = band_raw.strip() if isinstance(band_raw, str) else ""
    if band in _VIEW_SPEC_BANDS:
        spec["band"] = band
    elif band:
        drops.append({"id": nid, "reason": "view_spec_invalid_band", "band": band_raw})
    face_raw = raw.get("face")
    face = face_raw.strip() if isinstance(face_raw, str) else ""
    if face in _VIEW_SPEC_FACES:
        spec["face"] = face
    elif face:
        drops.append({"id": nid, "reason": "view_spec_invalid_face", "face": face_raw})
    from_raw = raw.get("view_from_fid")
    from_fid = from_raw.strip() if isinstance(from_raw, str) else ""
    if from_fid and from_fid not in grounded_fids:
        drops.append(
            {
                "id": nid,
                "reason": "view_spec_view_from_fid_not_grounded",
                "view_from_fid": from_fid,
            }
        )
        from_fid = ""
    spec["view_from_fid"] = from_fid
    range_raw = raw.get("range_hint_m")
    try:
        range_hint = float(range_raw) if range_raw is not None else 0.0
    except (TypeError, ValueError):
        drops.append(
            {
                "id": nid,
                "reason": "view_spec_invalid_range_hint_m",
                "range_hint_m": range_raw,
            }
        )
        range_hint = 0.0
    if range_hint < 0.0:
        drops.append(
            {
                "id": nid,
                "reason": "view_spec_negative_range_hint_m",
                "range_hint_m": range_hint,
            }
        )
        range_hint = 0.0
    spec["range_hint_m"] = range_hint
    return spec, drops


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
            spec, spec_drops = _normalise_view_spec(
                node.get("view_spec"),
                kind="leaf",
                grounded_fids=grounded_fids,
                nid=nid,
            )
            node["view_spec"] = spec
            drops.extend(spec_drops)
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
            spec, spec_drops = _normalise_view_spec(
                node.get("view_spec"),
                kind="composition",
                grounded_fids=grounded_fids,
                nid=nid,
            )
            node["view_spec"] = spec
            drops.extend(spec_drops)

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
        view_intent_raw = str(entry.get("view_intent") or "any").strip().lower()
        view_intent = (
            view_intent_raw if view_intent_raw in _OBSERVATION_VIEW_INTENTS else "any"
        )
        view_face_raw = str(entry.get("view_face") or "any").strip().lower()
        view_face = view_face_raw if view_face_raw in _OBSERVATION_VIEW_FACES else "any"
        view_from_raw = entry.get("view_from_fid")
        view_from_fid: str | None = None
        if isinstance(view_from_raw, str):
            v = view_from_raw.strip()
            if v and v.lower() != "null":
                if v in grounded_fids:
                    view_from_fid = v
                else:
                    # Anchor cue points at an ungrounded fid; drop the
                    # cue but keep the observation — the examiner can
                    # still answer the leaves without the directional
                    # prior.
                    view_from_fid = None
        intel_target = str(entry.get("intel_target") or "").strip()
        clean.append(
            {
                "target_fid": target_fid,
                "target_pose": target_pose,
                "question_ids": question_ids,
                "priority": priority,
                "view_intent": view_intent,
                "view_face": view_face,
                "view_from_fid": view_from_fid,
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


def _stage2b_grounding_findings(
    *,
    question_drops: list[dict],
    observation_drops: list[dict],
    grounded_fids: set[str],
) -> list[RepairFinding]:
    """Build :class:`RepairFinding` list from Stage 2b validator drops.

    Covers four predicate classes:

      - ``leaf_referent_fid_not_grounded``: leaf's ``referent_fid`` was
        a string but not in the grounded set.
      - ``target_fid_not_grounded``: observation's ``target_fid`` was a
        string but not in the grounded set.
      - ``leaf_missing_referent_fid``: leaf carried no
        ``referent_fid`` at all (closes the h0 case that slipped past
        the original "not grounded" gate).
      - ``observation_target_unset``: observation submitted with both
        ``target_fid`` and ``target_pose`` null (the synthesizer
        cannot place such a stop).
    """
    findings: list[RepairFinding] = []
    grounded_list = sorted(grounded_fids)
    for d in question_drops:
        reason = d.get("reason")
        leaf_id = str(d.get("id") or "")
        if reason == "leaf_referent_fid_not_grounded":
            ref = d.get("referent_fid")
            if isinstance(ref, str) and ref:
                findings.append(
                    RepairFinding(
                        kind="leaf_referent_fid_not_grounded",
                        offender_id=leaf_id,
                        offender_value=ref,
                        explanation=(
                            f"leaf {leaf_id!r} referent_fid={ref!r} is not "
                            "in the grounded set"
                        ),
                        context={"grounded": grounded_list},
                    )
                )
        elif reason == "leaf_missing_referent_fid":
            findings.append(
                RepairFinding(
                    kind="leaf_missing_referent_fid",
                    offender_id=leaf_id,
                    offender_value="",
                    explanation=(f"leaf {leaf_id!r} is missing a ``referent_fid``"),
                    context={"grounded": grounded_list},
                )
            )
    for d in observation_drops:
        reason = d.get("reason")
        if reason == "target_fid_not_grounded":
            tgt = d.get("target_fid")
            if isinstance(tgt, str) and tgt:
                findings.append(
                    RepairFinding(
                        kind="target_fid_not_grounded",
                        offender_id="",
                        offender_value=tgt,
                        explanation=(
                            f"observation target_fid={tgt!r} is not in the grounded set"
                        ),
                        context={"grounded": grounded_list},
                    )
                )
        elif reason == "both_target_fid_and_target_pose_null":
            findings.append(
                RepairFinding(
                    kind="observation_target_unset",
                    offender_id="",
                    offender_value="",
                    explanation=(
                        "observation has neither ``target_fid`` nor ``target_pose`` set"
                    ),
                    context={"grounded": grounded_list},
                )
            )
    return findings


_STOP_RECORD_EVIDENCE_POLICY = RepairPolicy(
    # Per-stop record_evidence demotion. Outer
    # ``advance_reasoner_one_round`` for-loop owns the retry budget via
    # ``max_tool_turns`` (default 8); the driver fires once per outer
    # turn so max_attempts here is the bookkeeping cap on a single
    # demotion event.
    site="stop_record_evidence",
    max_attempts=1,
    template="by-finding",
    transcript_kind="stop_round_terminal",
)

# Stage 2a tool-loop policies. The outer ``while stage2_tool_turns <
# MAX_STAGE2_TOOL_TURNS`` loop owns the turn budget; each site validates
# once per turn (max_attempts=1) and the next iteration carries the
# repair forward.
_STAGE2A_DUP_DISPATCH_POLICY = RepairPolicy(
    site="stage2a_dup_dispatch",
    max_attempts=1,
    template="protocol-shape",
    transcript_kind="stage2a_dup_dispatch",
)
_STAGE2A_NUDGE_POLICY = RepairPolicy(
    site="stage2a_nudge",
    max_attempts=1,
    template="protocol-shape",
    transcript_kind="stage2a_nudge",
)
_STAGE2A_EMPTY_POLICY = RepairPolicy(
    site="stage2a_empty",
    max_attempts=1,
    template="empty-turn",
    transcript_kind="stage2a_empty",
)
_STAGE2A_PROSE_POLICY = RepairPolicy(
    site="stage2a_prose",
    max_attempts=1,
    template="protocol-shape",
    transcript_kind="stage2a_prose",
)
_STAGE2A_INVALID_TOOL_POLICY = RepairPolicy(
    site="stage2a_invalid_tool",
    max_attempts=1,
    template="protocol-shape",
    transcript_kind="stage2a_invalid_tool",
)


def _commit_stage2a_repair(
    *,
    reasoner: Reasoner,
    transcript: list[dict] | None,
    rid_tag: str,
    policy: RepairPolicy,
    findings: list[RepairFinding],
    attempt: int,
) -> None:
    """Stage 2a sites all share the same shape: render template, append
    to reasoner, write transcript event, log warning.
    """
    record_repair_transcript(
        transcript=transcript,
        policy=policy,
        attempt=attempt,
        findings=findings,
        cap_reached=False,
    )
    log_repair_event(
        rid_tag=rid_tag,
        policy=policy,
        attempt=attempt,
        findings=findings,
        cap_reached=False,
    )
    reasoner.append_repair(render_repair_message(policy=policy, findings=findings))


def _commit_record_evidence_repair(
    *,
    reasoner: Reasoner,
    revoked_id: str,
    transcript: list[dict] | None,
    rid_tag: str,
    findings: list[RepairFinding],
    turn_idx: int,
) -> None:
    """Revoke the demoted record_evidence pair, log + transcript the
    repair, append the [Repair] turn. Symmetric across the
    ``missing_leader_or_rationale`` and ``leader_invalid`` branches.
    """
    if revoked_id:
        reasoner.revoke_last_tool_call(revoked_id)
    record_repair_transcript(
        transcript=transcript,
        policy=_STOP_RECORD_EVIDENCE_POLICY,
        attempt=turn_idx + 1,
        findings=findings,
        cap_reached=False,
    )
    log_repair_event(
        rid_tag=rid_tag,
        policy=_STOP_RECORD_EVIDENCE_POLICY,
        attempt=turn_idx + 1,
        findings=findings,
        cap_reached=False,
    )
    reasoner.append_repair(
        render_repair_message(policy=_STOP_RECORD_EVIDENCE_POLICY, findings=findings)
    )


from worlds.search._stage import stage as net_meter_stage
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext, dispatch_tool
from worlds.search.parse_compile.gate import (
    snap_target_to_prebake as _snap_target_to_prebake,
)
from worlds.search.parse_compile.homework_packets import (
    DONE_QUERYING_TOOL,
    RECORD_EVIDENCE_TOOL,
    STAGE1_PLAN_SCHEMA,
    SUBMIT_HIGH_LEVEL_SCORES_TOOL,
    SUBMIT_TOUR_PLAN_SCHEMA,
    build_intel_packet,
    build_tools_packet,
    build_tour_plan_packet,
    combine_split_bindings,
    infer_evidence_kind,
    top_candidate_feature_id,
)
from worlds.search.parse_compile.reasoner_agent import Reasoner

log = logging.getLogger(__name__)


# Stage-2a has a *safety* cap (``MAX_STAGE2_TOOL_TURNS``) that exists
# only to prevent a wedged reasoner from looping forever. The intended
# transition out of Stage 2a is ``done_querying`` from the reasoner; the
# packet pushes hard on judicious tool use so the model commits the
# sentinel as soon as it has grounded every anchor. The cap is set
# high enough that a normal flow never hits it.
#
# A soft nudge fires at ``STAGE2_NUDGE_AT_TURN`` to remind the reasoner
# the sentinel exists when it has already issued many queries; this
# is how we get the model to commit without the cap doing the work.

MAX_STAGE2_TOOL_TURNS: int = 60
STAGE2_NUDGE_AT_TURN: int = 12
MAX_EMPTY_RESPONSES: int = 3


@dataclass
class Stage1Output:
    """What stage 1 returns. Holds the live reasoner for stages 2/3."""

    plan: dict
    reasoner: Reasoner
    instruction: str
    transcript: list[dict] = field(default_factory=list)

    def to_checkpoint_dict(self) -> dict:
        """Serializable view for run-checkpointing.

        Excludes ``reasoner`` because it holds vLLM client state that is not
        meaningful to round-trip; the resume path reads the saved render
        spec directly and never replays the reasoner loop.
        """
        return {
            "plan": dict(self.plan or {}),
            "instruction": self.instruction,
            "transcript": [dict(m) for m in (self.transcript or [])],
        }


@dataclass
class Stage1Stub:
    """Resumed stand-in for ``Stage1Output``.

    Carries plan + instruction + transcript only. ``reasoner`` is absent
    because resume paths never replay the reasoner loop; they read the
    saved render spec from the post-stage3 checkpoint.
    """

    plan: dict
    instruction: str
    transcript: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict) -> "Stage1Stub":
        return cls(
            plan=dict(payload.get("plan") or {}),
            instruction=str(payload.get("instruction") or ""),
            transcript=[dict(m) for m in (payload.get("transcript") or [])],
        )

    def rebuild_for_stage2_3(
        self,
        *,
        vllm_url: str,
        model: str,
        api_key: str,
        seed: int | None,
        reasoner_index: int | None,
        sensor_description: str = "",
    ) -> "Stage1Output":
        """Materialise a fresh ``Stage1Output`` with a new reasoner.

        Used by the run-checkpointing resume path when ``--resume-from``
        targets a phase at or after Stage 2 but the saved Stage 1
        artefacts only carry the plan (live agent state was never
        serialized). The fresh reasoner starts with its system prompt only;
        Stage 2's tools packet supplies the SAM detection summary
        explicitly, so the reasoner does not need a Stage-1 conversation
        history to proceed.
        """
        reasoner = Reasoner(
            vllm_url=vllm_url,
            model=model,
            api_key=api_key,
            seed=seed,
            reasoner_index=reasoner_index,
            sensor_description=sensor_description,
        )
        return Stage1Output(
            plan=dict(self.plan or {}),
            reasoner=reasoner,
            instruction=self.instruction,
            transcript=list(self.transcript),
        )


@dataclass
class _StageToolHistory:
    """Cumulative ground-truth record of reasoner graph/SAM tool calls.

    Populated by ``_dispatch_reasoner_tool_calls`` and consumed by the
    dashboard, which surfaces the per-tool log alongside the reasoner
    transcript. The orchestrator itself does not act on this record;
    it stores enough context (search args, returned ids, feature
    metadata) for downstream panels to attribute receipt bindings
    back to the calls that surfaced them.
    """

    searches: list[dict] = field(default_factory=list)
    feature_lookups: dict[str, set[str]] = field(default_factory=dict)
    feature_lookup_meta: dict[str, dict] = field(default_factory=dict)

    def record(self, name: str, args: dict, result: object) -> None:
        # ``dispatch_tool`` serialises cacheable-tool results to a JSON
        # string before returning (so cache hits and live calls are
        # byte-identical). Decode here so the per-tool branches can
        # introspect lists/dicts. ``extra_dispatch`` callables (e.g.
        # ``submit_resolution_receipt``) return raw dicts that pass
        # through unchanged.
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (json.JSONDecodeError, TypeError, ValueError):
                return
        if name == "search_features":
            ids: list[str] = []
            id_to_meta: dict[str, dict] = {}
            if isinstance(result, list):
                for r in result:
                    if isinstance(r, dict) and r.get("id"):
                        rid = str(r["id"])
                        ids.append(rid)
                        id_to_meta[rid] = {
                            "name": r.get("name"),
                            "category": r.get("category"),
                        }
                        # First 8 entries get fuller metadata; the rest
                        # are id-only so the rendered block stays bounded.
                        if len(id_to_meta) >= 8:
                            break
            self.searches.append(
                {
                    "query": args.get("query"),
                    "category": args.get("category"),
                    "anchor_feature_id": args.get("anchor_feature_id"),
                    "relation": args.get("relation"),
                    "direction": args.get("direction"),
                    "returned_ids": ids,
                    "id_to_meta": id_to_meta,
                }
            )
        elif name == "get_feature_context":
            fid = args.get("feature_id")
            if not fid:
                return
            relations: set[str] = set()
            for r in args.get("include_relations") or []:
                if isinstance(r, str) and r:
                    relations.add(r)
            if args.get("related_to"):
                relations.add("related_to")
            if args.get("within_m") is not None or args.get("within_top_k") is not None:
                relations.add("proximity")
            if args.get("include_short_side_neighbors"):
                relations.add("short_side_neighbors")
            if not relations:
                relations.add("canonical")
            self.feature_lookups.setdefault(str(fid), set()).update(relations)
            # Capture name + category + a brief neighbor preview so
            # downstream panels can attribute the binding to the call
            # without re-issuing it.
            ctx_meta = self.feature_lookup_meta.setdefault(str(fid), {})
            if isinstance(result, dict):
                if "name" not in ctx_meta and result.get("name"):
                    ctx_meta["name"] = result["name"]
                if "category" not in ctx_meta and result.get("category"):
                    ctx_meta["category"] = result["category"]
                neighbours_preview: list[str] = []
                for bucket_key in (
                    "neighbors",
                    "adjacent",
                    "contains",
                    "overlaps",
                    "proximity",
                    "short_side_neighbors",
                ):
                    bucket = result.get(bucket_key)
                    if isinstance(bucket, list):
                        for entry in bucket[:3]:
                            if isinstance(entry, dict):
                                eid = entry.get("id") or entry.get("feature_id")
                                ename = entry.get("name") or entry.get("category")
                                if eid:
                                    neighbours_preview.append(
                                        f"{bucket_key}:{eid}"
                                        + (f"({ename})" if ename else "")
                                    )
                            elif isinstance(entry, str):
                                neighbours_preview.append(f"{bucket_key}:{entry}")
                            if len(neighbours_preview) >= 6:
                                break
                    if len(neighbours_preview) >= 6:
                        break
                if neighbours_preview:
                    ctx_meta.setdefault("neighbours", neighbours_preview)


    def grounded_feature_ids(self) -> list[str]:
        """Feature ids the reasoner has read context for or surfaced via search."""
        ids: set[str] = set(self.feature_lookups.keys())
        for s in self.searches:
            for fid in s.get("returned_ids") or []:
                ids.add(fid)
        return sorted(ids)


# Empty-response counters are telemetry-driven nudges. An empty Qwen3
# reply usually means the model spent its output-token budget inside
# ``<think>...</think>``: the qwen3 reasoning parser strips that region
# into ``reasoning_content`` and what's left of ``content`` is empty.
# The model did generate output, just didn't commit anything the
# dispatcher can act on. The right answer is to nudge it ("commit now,
# less thinking, more emit") rather than drop the reasoner on the
# first miss; ``MAX_EMPTY_RESPONSES`` is the safety net.

# Prose-style call detection: a function-name token followed by an
# opening paren in the assistant's post-</think> content, when the model
# was supposed to emit a real tool call instead. Tool names are
# extracted from the live tool list at the call site so this stays
# open-vocabulary; the regex just enforces the ``name(`` shape.
_PROSE_CALL_NAME_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def _prose_call_hits(text: str, registered_tools: list[dict]) -> list[tuple[str, str]]:
    """Like ``_names_called_in_prose`` but also returns a quoted snippet.

    Each tuple is ``(name, snippet)`` where ``snippet`` is a short window
    of the prose around the offending ``name(...)`` substring (including
    a few characters before and the parenthesised tail, capped). The
    snippet is what the [Repair] message quotes back to the model so the
    model knows exactly which sentence it wrote that did not commit the
    call.
    """
    if not text:
        return []
    registered = {
        (t.get("function") or {}).get("name") or "" for t in registered_tools or []
    }
    registered.discard("")
    if not registered:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _PROSE_CALL_NAME_RE.finditer(text):
        name = m.group(1)
        if name not in registered or name in seen:
            continue
        seen.add(name)
        start = max(0, m.start() - 24)
        end = min(len(text), m.end() + 96)
        window = text[start:end].replace("\n", " ").strip()
        if start > 0:
            window = "..." + window
        if end < len(text):
            window = window + "..."
        out.append((name, window))
    return out


def _did_you_mean_features(
    ctx: ToolContext,
    query: str,
    *,
    top_k: int = 3,
    min_ratio: float = 0.4,
) -> list[dict]:
    """Top-k closest feature names to ``query`` by sequence similarity.

    Used to attach a "did you mean" hint to an empty ``search_features``
    result so the model can self-correct on the spot when its own
    Stage-1 plan carried an OCR-corrupted or typo'd anchor name (e.g.
    "bluc retangleound" -> "blue rectangle ground"). Walks the entire
    per-tile feature index, scores each named feature with
    ``difflib.SequenceMatcher``, and returns the highest-scoring few.
    Open-vocabulary by construction: no token list, no synonym
    dictionary, no class filter.
    """
    import difflib

    q = (query or "").strip().lower()
    if not q:
        return []
    feature_index: dict = getattr(ctx, "_feature_index", {}) or {}
    scored: list[tuple[float, str, str, str]] = []
    for fid, info in feature_index.items():
        if not isinstance(info, dict):
            continue
        feat = info.get("feature") or {}
        name = (feat.get("name") if isinstance(feat, dict) else None) or ""
        name = name.strip()
        if not name:
            continue
        ratio = difflib.SequenceMatcher(None, q, name.lower()).ratio()
        if ratio >= min_ratio:
            scored.append((ratio, fid, info.get("category") or "?", name))
    scored.sort(reverse=True)
    return [
        {"id": fid, "category": cat, "name": name, "similarity": round(r, 2)}
        for r, fid, cat, name in scored[:top_k]
    ]


def _format_dup_event(
    *,
    name: str,
    args: dict,
    cached_result: str | None,
    max_arg_len: int = 200,
    max_result_len: int = 400,
) -> str:
    """Render one duplicate-dispatch event for the [Repair] message.

    The model failed to recognise it had already executed this exact
    call. Quoting the args and a preview of the cached result inline
    forces the model to see the answer it already has, instead of
    re-issuing the same query.
    """
    try:
        args_blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args_blob = str(args)
    if len(args_blob) > max_arg_len:
        args_blob = args_blob[:max_arg_len] + "..."
    body = [f"  - {name}({args_blob})"]
    if cached_result is not None:
        preview = cached_result.strip()
        if len(preview) > max_result_len:
            preview = preview[:max_result_len] + "..."
        body.append(f"    cached result: {preview}")
    return "\n".join(body)


@dataclass
class _DispatchHistory:
    """Per-stage, per-reasoner cache of dispatched tool calls.

    Hashes ``(name, sorted_args_json)`` so key-order in arguments does
    not generate spurious cache misses. On a repeat call the cached
    JSON-serialised result is replayed and a repair message is appended
    to the reasoner's transcript — the underlying tool is not re-run.

    Why local rather than reusing ``ToolContext.cache``: the upstream
    cache exists so live calls and replays produce byte-identical
    payloads; it does not signal "this is a duplicate" back to the
    caller. We need that signal here so the repair-round counter and
    the reasoner-side repair message fire only on duplicates, not on
    every cached hit (cached hits across retry rounds are normal
    when arg order shifts).
    """

    seen: dict[str, str] = field(default_factory=dict)

    def key(self, name: str, args: dict) -> str:
        try:
            args_blob = json.dumps(args, sort_keys=True, default=str)
        except (TypeError, ValueError):
            args_blob = repr(sorted((args or {}).items()))
        h = hashlib.sha1(f"{name}\0{args_blob}".encode("utf-8")).hexdigest()
        return h

    def lookup(self, name: str, args: dict) -> str | None:
        return self.seen.get(self.key(name, args))

    def remember(self, name: str, args: dict, result: object) -> None:
        if isinstance(result, str):
            payload = result
        else:
            try:
                payload = json.dumps(result, default=str)
            except (TypeError, ValueError):
                payload = str(result)
        self.seen[self.key(name, args)] = payload


class ReasonerDropped(Exception):
    """Raised by the orchestrator to drop a reasoner mid-stage.

    ``reason`` is a structured short string
    (``<failure_kind>:<detail>``) recorded into the run log and
    surfaced into the failed-reasoner dict so the grader and
    fusion code can account for the missing slot.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _expected_anchor_names(plan: dict) -> list[str]:
    """Names the Stage-2 receipt is expected to cover.

    ``target_noun`` first, then every ``anchors[*].name_or_concept``,
    then every ``sam_concepts[*].class`` whose ``role == "anchor"``.
    De-duplicated and stripped. Used by the Stage-2 receipt prompt to
    quote anchor names back to the reasoner, AND by the timeout fallback
    to synthesise a fully-unresolved receipt.

    SAM-segmented concepts that the operator named for spatial
    grounding are first-class anchors regardless of whether they
    prebake as named OSM features. The reasoner must address them in
    the receipt (binding to a detected_<N> SAM mask via
    evidence_kind=sam, or marking unresolved). A runtime detection
    is just as valid a spatial anchor as a named OSM feature — the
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
    # must ground (or honestly mark unresolved) — never just ignored.
    for sc in (plan or {}).get("sam_concepts") or []:
        if not isinstance(sc, dict):
            continue
        if str(sc.get("role") or "").strip().lower() != "anchor":
            continue
        cls = str(sc.get("class") or "").strip()
        if cls and cls not in out:
            out.append(cls)
    return out


def run_stage1(
    *,
    instruction: str,
    tile_summary: str,
    vllm_url: str,
    reasoner_model: str,
    api_key: str = "EMPTY",
    seed: int | None = None,
    reasoner_index: int | None = None,
    evidence_brief: str = "",
    prior_bindings_block: str = "",
    sensor_description: str = "",
    cancel_event: threading.Event | None = None,
) -> Stage1Output:
    """Run Stage 1 as one thinking + structured-output call.

    The reasoner reasons inside ``<think>...</think>`` over the operator
    instruction + tile summary + any prior-turn evidence, then commits
    a ``STAGE1_PLAN_SCHEMA``-shaped JSON object after ``</think>``.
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
        prior_bindings_block=prior_bindings_block,
    )
    reasoner.append_user(packet)

    with net_meter_stage("stage1_reasoner"):
        plan = reasoner.step_structured(STAGE1_PLAN_SCHEMA, schema_name="stage1_plan")

    transcript: list[dict] = [
        {"stage": "intel", "round": 0, "kind": "plan", "plan": plan},
    ]

    return Stage1Output(
        plan=plan,
        reasoner=reasoner,
        instruction=instruction,
        transcript=transcript,
    )


def _call_key(name: str, args: dict) -> str:
    """Stable hash over ``(name, sorted_args_json)`` for intra-batch dedup.

    Mirrors ``_DispatchHistory.key`` so the in-batch coalescing key and
    the cross-turn dedup key collide on identical calls.
    """
    try:
        args_blob = json.dumps(args, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args_blob = repr(sorted((args or {}).items()))
    return hashlib.sha1(f"{name}\0{args_blob}".encode("utf-8")).hexdigest()


class _DispatchTarget(Protocol):
    """Duck-typed interface the dispatcher reads off an agent.

    Both ``Reasoner`` and ``GraderAgent`` satisfy this. Declaring it
    as a Protocol keeps the dispatcher agent-agnostic without forcing
    a class hierarchy or a forward-reference into the grader module.
    """

    def append_tool_result(
        self, tool_call_id: str, name: str, result: _Any
    ) -> None: ...

    def append_repair(self, message: str) -> None: ...


def _dispatch_reasoner_tool_calls(
    reasoner: _DispatchTarget,
    tool_calls: list[dict],
    ctx: ToolContext,
    *,
    extra_dispatch: dict | None = None,
    history: _StageToolHistory | None = None,
    dispatch_history: _DispatchHistory | None = None,
    terminal_tool_names: frozenset[str] = frozenset(),
) -> tuple[list[dict], int]:
    """Dispatch tool calls concurrently and append results in order.

    Non-terminal tools (graph + SAM lookups; HTTP-bound) fan out across
    a ThreadPoolExecutor so a batch of N parallel ``tool_calls`` pays
    roughly one HTTP round-trip instead of N. Terminal tools (anything
    in ``terminal_tool_names``) run serially on the orchestrator thread
    because their ``extra_dispatch`` callbacks mutate closure-captured
    state and are not thread-safe.

    Intra-batch deduplication: when the same ``(name, args)`` appears
    twice in one batch (excluding terminals), the underlying tool runs
    once and both ``tool_call_id``s receive the same result. Cross-turn
    deduplication via ``dispatch_history`` is unchanged: a key already
    in the history short-circuits to the cached payload and contributes
    one entry to the ``[Repair]`` message regardless of how many times
    it appears in this batch.

    ``extra_dispatch`` is a name -> callable map for tools that aren't
    in the graph-tools registry (e.g. ``done_querying`` is captured by
    Stage 2). Each callable takes ``(args)`` and returns a
    JSON-serialisable result.

    Returns ``(events, n_duplicates)``; ``events`` follows input order.
    """
    extra_dispatch = extra_dispatch or {}
    events: list[dict | None] = [None] * len(tool_calls)
    duplicates = 0
    duplicates_seen_this_batch: set[str] = set()
    dup_details: list[str] = []

    # Pre-pass: classify each tc and build the unique-task map.
    # Per-tc record fields:
    #   tc, name, args, mode ∈ {"cached", "unique", "intra_dup"},
    #   batch_key (for "unique" + "intra_dup"), result (for "cached").
    records: list[dict] = []
    unique_tasks: dict[str, tuple[str, dict, bool]] = {}
    intra_seen: set[str] = set()
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        is_terminal = bool(name) and name in terminal_tool_names

        cached: str | None = None
        if dispatch_history is not None and name and not is_terminal:
            cached = dispatch_history.lookup(name, args)
        if cached is not None:
            dup_details.append(
                _format_dup_event(name=name, args=args, cached_result=cached)
            )
            if name not in duplicates_seen_this_batch:
                duplicates_seen_this_batch.add(name)
                duplicates += 1
            records.append(
                {
                    "tc": tc,
                    "name": name,
                    "args": args,
                    "mode": "cached",
                    "result": cached,
                }
            )
            continue

        if name and not is_terminal:
            batch_key = _call_key(name, args)
            if batch_key in intra_seen:
                records.append(
                    {
                        "tc": tc,
                        "name": name,
                        "args": args,
                        "mode": "intra_dup",
                        "batch_key": batch_key,
                    }
                )
                continue
            intra_seen.add(batch_key)
        else:
            # Terminal tools and empty-name tcs are not coalesced; each
            # gets a fresh key so its dispatch is unique.
            batch_key = f"tc_{id(tc)}"

        unique_tasks[batch_key] = (name, args, is_terminal)
        records.append(
            {
                "tc": tc,
                "name": name,
                "args": args,
                "mode": "unique",
                "batch_key": batch_key,
            }
        )

    def _run_one(name: str, args: dict) -> object:
        try:
            if name in extra_dispatch:
                return extra_dispatch[name](args)
            return dispatch_tool(ctx, name, args)
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return {"error": f"{type(e).__name__}: {e}"}

    results_by_key: dict[str, object] = {}
    non_terminal_keys = [k for k, v in unique_tasks.items() if not v[2]]
    terminal_keys = [k for k, v in unique_tasks.items() if v[2]]

    if non_terminal_keys:
        max_workers = min(8, len(non_terminal_keys))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="dispatch-tool"
        ) as pool:
            future_to_key = {
                pool.submit(_run_one, unique_tasks[k][0], unique_tasks[k][1]): k
                for k in non_terminal_keys
            }
            for fut in as_completed(future_to_key):
                results_by_key[future_to_key[fut]] = fut.result()

    for k in terminal_keys:
        name, args, _ = unique_tasks[k]
        results_by_key[k] = _run_one(name, args)

    # Post-pass: in input order, finalise each tc.
    remembered_keys: set[str] = set()
    for idx, rec in enumerate(records):
        name = rec["name"]
        args = rec["args"]
        if rec["mode"] == "cached":
            result: object = rec["result"]
            is_duplicate = True
        else:
            result = results_by_key[rec["batch_key"]]
            is_duplicate = False

        # Inline-diagnostic hook: when search_features returns nothing,
        # attach a "did you mean" list so the model can correct a
        # corrupted query (typo, OCR drift, mid-word characters dropped)
        # at the point of the failure instead of waiting for a stage
        # cap. Only fires for non-duplicate, non-error, truly-empty
        # results so we never override a real list. Reflects the
        # post-processed result back into ``results_by_key`` so a
        # later intra-batch duplicate of the same call sees the same
        # diagnostic.
        if (
            not is_duplicate
            and name == "search_features"
            and isinstance(result, list)
            and len(result) == 0
        ):
            query_text = str(args.get("query") or "").strip()
            if len(query_text) >= 4:
                hints = _did_you_mean_features(ctx, query_text)
                if hints:
                    result = {
                        "matches": [],
                        "no_matches": True,
                        "query": query_text,
                        "diagnostic": (
                            f"search_features returned no matches for "
                            f"query={query_text!r}. The closest feature "
                            "names in this tile by character similarity "
                            "are listed under did_you_mean. If your "
                            "query was a typo or corrupted spelling, "
                            "re-search using the canonical name. If "
                            "none of these are right, declare the "
                            "anchor unresolved in "
                            "submit_resolution_receipt."
                        ),
                        "did_you_mean": hints,
                    }
                    results_by_key[rec["batch_key"]] = result

        is_terminal = bool(name) and name in terminal_tool_names
        if (
            dispatch_history is not None
            and rec["mode"] == "unique"
            and name
            and not is_terminal
            and rec["batch_key"] not in remembered_keys
        ):
            dispatch_history.remember(name, args, result)
            remembered_keys.add(rec["batch_key"])

        if history is not None:
            history.record(name, args, result)
        reasoner.append_tool_result(rec["tc"].get("id") or "", name, result)
        events[idx] = {
            "tool": name,
            "args": args,
            "result_kind": type(result).__name__,
            "duplicate": is_duplicate,
        }

    if duplicates:
        # Quote the offending (name, args) and the cached result inline
        # so the model literally sees the answer it already has. The
        # previous generic message ("vary the call") often produced
        # byte-identical re-issues because the model never recognised
        # it had the answer.
        body = "\n".join(dup_details) if dup_details else ""
        explanation = (
            "You re-issued tool call(s) you already executed this stage "
            "with identical arguments. The cached result is shown below; "
            "you already have this information. Read the cached result, "
            "act on what it tells you (call ``done_querying`` and commit "
            "the tour plan with the feature_id you found, or declare the "
            "binding unresolved if the result is empty), or move to a "
            "different query (different feature_id, different concept, "
            "different anchor). Do not re-issue the same call.\n\n"
            "Duplicate calls and their cached results:\n" + body
        )
        findings = [
            RepairFinding(
                kind="duplicate_dispatch",
                explanation=explanation,
            )
        ]
        # _dispatch_reasoner_tool_calls is shared across Stage 2a and the
        # per-stop reasoner round; the rid_tag is not threaded in. Log
        # with the unified shape so the bench scrapers see this site
        # fire even without a transcript context.
        log_repair_event(
            rid_tag="",
            policy=_STAGE2A_DUP_DISPATCH_POLICY,
            attempt=int(duplicates) or 1,
            findings=findings,
            cap_reached=False,
        )
        reasoner.append_repair(
            render_repair_message(
                policy=_STAGE2A_DUP_DISPATCH_POLICY, findings=findings
            )
        )
    return events, duplicates  # type: ignore[return-value]


def run_stages_2_3(
    stage1: Stage1Output,
    *,
    ctx: ToolContext,
    reasoner_id: int | None = None,
    cancel_event: threading.Event | None = None,
    sam_concept_union: list[str] | None = None,
    delta_intel: str | None = None,
) -> dict:
    """Run Stage 2 (tools + tour plan).

    ``ctx`` is the per-reasoner tool context over the one world-state
    graph (prebake seed plus any in-flight detections the SAM pass
    upserted), so ``search_features`` / ``get_feature_context`` return
    the provenance-tagged surface the reasoner queries.

    When ``delta_intel`` is set this is a follow-on operator turn: the
    reasoner is the live persistent agent from a prior compile and already
    carries that turn's full transcript, so the new intel is appended as
    a continuation before the Stage-2a tools packet. The reasoner is free to
    re-query the (now evidence-enriched) graph, resolve what it can,
    answer earlier questions, raise new ones, and re-commit a tour plan
    that reflects both turns. Single-turn calls leave ``delta_intel`` None.

    Returns a dict carrying ``transcript``, ``stage2_receipt`` (the
    last accepted submit_resolution_receipt payload, or ``None``),
    ``tour_plan_observations``, ``questions``, ``reasoner`` (the live
    persistent agent), and ``dropped`` / ``dropped_reason`` (set when
    the orchestrator escalation drops the reasoner mid-stage; the
    compiler treats a dropped reasoner as a failed slot in the
    ensemble).
    """
    reasoner = stage1.reasoner
    # Refresh the reasoner's per-slot cancel hook for this Stage 2/3 race.
    # The Stage 1 race owned an earlier event that is now done with;
    # the persistent reasoner instance carries forward across stages, so
    # we rebind it to the fresh slot event the Stage 2/3 race issued.
    reasoner.cancel_event = cancel_event
    transcript = list(stage1.transcript)
    rid_tag = f"r{reasoner_id}" if reasoner_id is not None else "h?"
    tool_history = _StageToolHistory()
    stage2_dispatch = _DispatchHistory()

    expected_anchors = _expected_anchor_names(stage1.plan)

    # Resolution receipt — populated either by the Stage-2b
    # structured-output call or, if the reasoner stalls, by the
    # synthesised all-unresolved fallback. Declared before the try
    # so the ReasonerDropped path can surface whatever was captured.
    receipt_payload: dict | None = None

    try:
        # --------------------------------------------------------------
        # Stage 2a — QUERIES
        # --------------------------------------------------------------
        # Read-only world-state queries iterate until the reasoner signals
        # ``done_querying``. The signal is an explicit no-arg tool
        # call rather than an empty turn so Qwen3's "ran out of <think>
        # budget" empty-content failure mode does not get confused with
        # deliberate completion.
        log.info(
            "%s stage 2 begin (anchors=%d)",
            rid_tag,
            len(expected_anchors),
        )
        stage2_t0 = time.monotonic()
        stage2_tool_turns = 0

        if delta_intel and delta_intel.strip():
            reasoner.append_user(
                "FOLLOW-ON OPERATOR INTEL (new report, mid-mission):\n"
                f"{delta_intel.strip()}\n\n"
                "This is an update to the same search, not a new mission. "
                "Fold it into what you already established. Re-query the "
                "world-state graph as needed (it now carries anything seen "
                "in flight), resolve what this clarifies, answer or revise "
                "the questions you raised earlier, and raise new ones if the "
                "update demands them. You will then re-commit a tour plan "
                "covering the updated belief."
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

        stage2a_extra = {"done_querying": _capture_done_querying}
        stage2a_tools = OPENAI_GRAPH_TOOLS + [DONE_QUERYING_TOOL]

        empty_response_count = 0
        stage2_transient_failures = 0
        # Same idea as Stage 3: a transient httpx error during Stage 2
        # should not kill the reasoner. Bound retries so a wedged
        # vLLM does not loop forever.
        # Race-level deadline (stage123_deadline_s, default 900s) is the
        # real wall-clock bound; keep this generous so transport flaps
        # do not drop a reasoner prematurely.
        MAX_STAGE2_TRANSIENT = 12

        while True:
            if stage2_tool_turns >= MAX_STAGE2_TOOL_TURNS:
                log.info(
                    "%s stage 2a cap reached after %d tool turns; "
                    "transitioning to receipt commit",
                    rid_tag,
                    stage2_tool_turns,
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "stage2a_cap_reached",
                        "turns": stage2_tool_turns,
                    }
                )
                break

            try:
                with net_meter_stage("stage2_tools"):
                    result = reasoner.step_tools(stage2a_tools, tool_choice="auto")
            except _RETRIABLE_LLM_ERRORS as exc:
                stage2_transient_failures += 1
                log.warning(
                    "%s stage 2a transient LLM error %d/%d: %s",
                    rid_tag,
                    stage2_transient_failures,
                    MAX_STAGE2_TRANSIENT,
                    _summarise_exc(exc),
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "transient_error",
                        "attempt": stage2_transient_failures,
                        "error": _summarise_exc(exc),
                    }
                )
                if stage2_transient_failures >= MAX_STAGE2_TRANSIENT:
                    raise ReasonerDropped(
                        f"stage2_transient_failures: {_summarise_exc(exc)}"
                    ) from exc
                time.sleep(min(15.0, 1.0 + 2.0 * stage2_transient_failures))
                continue

            stage2_transient_failures = 0

            if result["kind"] == "tool_call":
                events, _ = _dispatch_reasoner_tool_calls(
                    reasoner,
                    result["tool_calls"],
                    ctx,
                    extra_dispatch=stage2a_extra,
                    history=tool_history,
                    dispatch_history=stage2_dispatch,
                    terminal_tool_names=frozenset({"done_querying"}),
                )
                stage2_tool_turns += 1
                empty_response_count = 0
                transcript.append(
                    {"stage": "tools", "kind": "tool_calls", "events": events}
                )
                if done_signal[0]:
                    log.info(
                        "%s stage 2a done_querying after %d tool turns (%dms)",
                        rid_tag,
                        stage2_tool_turns,
                        int((time.monotonic() - stage2_t0) * 1000),
                    )
                    break
                # Soft nudge: when the reasoner has issued many queries
                # without committing, remind it the sentinel exists.
                # Fires once per reasoner. The aim is to get the
                # model to commit ``done_querying`` rather than have
                # the hard cap force the transition.
                if not nudged and stage2_tool_turns >= STAGE2_NUDGE_AT_TURN:
                    grounded = tool_history.grounded_feature_ids()
                    grounded_line = ""
                    if grounded:
                        shown = ", ".join(grounded[:8])
                        suffix = " ..." if len(grounded) > 8 else ""
                        grounded_line = (
                            f"\n\nFeature ids you have already grounded: "
                            f"{shown}{suffix}."
                        )
                    nudge_findings = [
                        RepairFinding(
                            kind="stage2a_nudge",
                            explanation=(
                                f"You have issued {stage2_tool_turns} queries "
                                "this stage. If you have grounded every "
                                "Stage-1 anchor (or established that an anchor "
                                "is not in the tile), call ``done_querying`` "
                                "now and the orchestrator will move you to "
                                "the receipt commit. Each additional query "
                                "costs latency for this reasoner without "
                                "buying more grounding." + grounded_line
                            ),
                        )
                    ]
                    _commit_stage2a_repair(
                        reasoner=reasoner,
                        transcript=transcript,
                        rid_tag=rid_tag,
                        policy=_STAGE2A_NUDGE_POLICY,
                        findings=nudge_findings,
                        attempt=stage2_tool_turns,
                    )
                    nudged = True
                continue

            # Text turn (no tool call this step). Empty content is
            # almost always Qwen3 burning <think> budget — repair the
            # protocol miss but keep iterating until the reasoner commits
            # a real tool call (or done_querying).
            text = (result.get("content") or "").strip()
            if not text:
                empty_response_count += 1
                grounded = tool_history.grounded_feature_ids()
                grounded_hint = ""
                if grounded:
                    shown = ", ".join(grounded[:8])
                    suffix = " ..." if len(grounded) > 8 else ""
                    grounded_hint = (
                        f"Feature ids you have already grounded this run: "
                        f"{shown}{suffix}. Use these directly; do not look "
                        "them up again."
                    )
                empty_findings = [
                    RepairFinding(
                        kind="empty_turn",
                        context={
                            "suggested_next_action": (
                                "emit a real tool_call (search_features, "
                                "get_feature_context) or ``done_querying`` "
                                "if you have grounded everything you can"
                            ),
                            "grounded_hint": grounded_hint,
                        },
                    )
                ]
                _commit_stage2a_repair(
                    reasoner=reasoner,
                    transcript=transcript,
                    rid_tag=rid_tag,
                    policy=_STAGE2A_EMPTY_POLICY,
                    findings=empty_findings,
                    attempt=empty_response_count,
                )
                if empty_response_count >= MAX_EMPTY_RESPONSES:
                    raise ReasonerDropped("stage2_no_progress")
                continue
            empty_response_count = 0

            # Prose-as-call detection: post-</think> output names a
            # registered tool with a paren but did not actually emit a
            # tool_call envelope. Repair via the [Repair] channel.
            prose_hits = _prose_call_hits(text, stage2a_tools)
            if prose_hits:
                prose_findings = [
                    RepairFinding(
                        kind="prose_call_hit",
                        offender_id=name,
                        offender_value=snippet,
                        explanation=(
                            "Your post-</think> output described tool calls "
                            "in prose without emitting them on the tool_call "
                            "channel. The calls did not happen; the "
                            "dispatcher only sees real tool_call envelopes "
                            "(the OpenAI function-calling shape the chat "
                            "completion API uses), not prose like 'I should "
                            "call X(...)'. Re-emit each call now through "
                            "the tool_call channel, with concrete arguments. "
                            "If you no longer need the call, emit "
                            "``done_querying`` instead."
                        ),
                    )
                    for name, snippet in prose_hits
                ]
                _commit_stage2a_repair(
                    reasoner=reasoner,
                    transcript=transcript,
                    rid_tag=rid_tag,
                    policy=_STAGE2A_PROSE_POLICY,
                    findings=prose_findings,
                    attempt=stage2_tool_turns + 1,
                )
                continue

            invalid_findings = [
                RepairFinding(
                    kind="invalid_tool_name",
                    explanation=(
                        "Stage 2 expects a tool call. Emit a world-state "
                        "query (search_features, get_feature_context) or "
                        "``done_querying`` if you are finished."
                    ),
                )
            ]
            _commit_stage2a_repair(
                reasoner=reasoner,
                transcript=transcript,
                rid_tag=rid_tag,
                policy=_STAGE2A_INVALID_TOOL_POLICY,
                findings=invalid_findings,
                attempt=stage2_tool_turns + 1,
            )

        # --------------------------------------------------------------
        # TOUR PLAN (structured-output commit)
        # --------------------------------------------------------------
        # Hand the reasoner a fresh prompt quoting back the anchor names it
        # must label, the feature ids it grounded, and the observations
        # rubric. The reply is one thinking + structured-output call
        # against SUBMIT_TOUR_PLAN_SCHEMA covering BOTH the receipt
        # (resolved / unresolved bindings + open_questions) and the
        # flat observations list (target + questions + view
        # preferences). The reasoner reasons inside
        # ``<think>...</think>`` and commits the JSON after
        # ``</think>``; xgrammar enforces the schema on the
        # post-``</think>`` span. The deterministic resolver picks
        # poses downstream.
        tour_plan_packet = build_tour_plan_packet(
            expected_anchors=list(expected_anchors),
            grounded_feature_ids=tool_history.grounded_feature_ids(),
            sam_concept_union=list(sam_concept_union or []),
        )
        reasoner.append_user(tour_plan_packet)
        receipt_payload: dict | None = None
        tour_plan_payload: dict | None = None

        # ``MAX_STAGE2B_TRANSIENT`` covers HTTP-level retries (5xx, read
        # timeouts). ``MAX_STAGE2B_GROUNDING_REPAIR`` covers semantic
        # validation: the reasoner authored leaves or observations that
        # reference feature ids it never grounded in Stage 2a.
        # ``tool_choice="auto"`` + xgrammar enforces schema shape only,
        # not cross-field referential integrity, so the only way to
        # close that gap is to dispatch the receipt, detect the
        # mismatch, and ask the reasoner to re-emit the payload with the
        # offending ids explicitly named.
        MAX_STAGE2B_TRANSIENT = 12  # see MAX_STAGE2_TRANSIENT
        MAX_STAGE2B_GROUNDING_REPAIR = 2
        stage2b_transient = 0
        stage2b_grounding_repair = 0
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
                with net_meter_stage("stage2_tour_plan"):
                    tour_plan_payload = reasoner.step_structured(
                        SUBMIT_TOUR_PLAN_SCHEMA,
                        schema_name="stage2_tour_plan",
                    )
            except _RETRIABLE_LLM_ERRORS as exc:
                stage2b_transient += 1
                log.warning(
                    "%s stage 2b transient LLM error %d/%d: %s",
                    rid_tag,
                    stage2b_transient,
                    MAX_STAGE2B_TRANSIENT,
                    _summarise_exc(exc),
                )
                transcript.append(
                    {
                        "stage": "tools",
                        "kind": "transient_error",
                        "phase": "tour_plan",
                        "attempt": stage2b_transient,
                        "error": _summarise_exc(exc),
                    }
                )
                if stage2b_transient >= MAX_STAGE2B_TRANSIENT:
                    raise ReasonerDropped(
                        f"stage2b_transient_failures: {_summarise_exc(exc)}"
                    ) from exc
                time.sleep(min(15.0, 1.0 + 2.0 * stage2b_transient))
                continue

            # The tour-plan payload subsumes the receipt. Carry the
            # receipt-shaped slice (resolved + unresolved bindings +
            # open_questions) so the downstream collapsers, prebake-snap,
            # candidate scorer, and grader continue to read the same shape
            # they have always read. The observations array lives alongside
            # under ``tour_plan_payload["observations"]`` and is handed to
            # the tour synthesizer at finalize time.
            if not isinstance(tour_plan_payload, dict):
                raise ReasonerDropped("stage2b_returned_non_dict")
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
            # transcript so the SPA can surface validator degradation.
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
            # feature ids it did not ground in Stage 2a, OR left a
            # leaf's referent_fid empty, OR submitted an observation
            # with both target_fid and target_pose null, ask it to
            # re-emit. The grounded set is exactly
            # ``tool_history.grounded_feature_ids()``.
            findings = _stage2b_grounding_findings(
                question_drops=question_drops,
                observation_drops=observation_drops,
                grounded_fids=grounded_fid_set,
            )
            tour_empty = not valid_leaf_ids or not observations_payload
            if (
                findings
                and tour_empty
                and stage2b_grounding_repair < MAX_STAGE2B_GROUNDING_REPAIR
            ):
                stage2b_grounding_repair += 1
                _stage2b_grounding_policy = RepairPolicy(
                    site="stage2b_grounding",
                    # Two attempts: tour_empty is a hard failure state,
                    # so two informative fix attempts are the budget
                    # before dropping the reasoner.
                    max_attempts=MAX_STAGE2B_GROUNDING_REPAIR,
                    template="by-finding",
                    transcript_kind="stage2b_grounding_repair",
                )
                cap_reached = stage2b_grounding_repair >= MAX_STAGE2B_GROUNDING_REPAIR
                record_repair_transcript(
                    transcript=transcript,
                    policy=_stage2b_grounding_policy,
                    attempt=stage2b_grounding_repair,
                    findings=findings,
                    cap_reached=cap_reached,
                )
                log_repair_event(
                    rid_tag=rid_tag,
                    policy=_stage2b_grounding_policy,
                    attempt=stage2b_grounding_repair,
                    findings=findings,
                    cap_reached=cap_reached,
                )
                message = render_repair_message(
                    policy=_stage2b_grounding_policy, findings=findings
                )
                reasoner.append_repair(message)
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
            "open_questions": tour_plan_payload.get("open_questions") or [],
        }
        # Collapse the split-arrays receipt (resolved_bindings +
        # unresolved_bindings) into the single ``bindings`` list shape
        # downstream consumers (tour synthesizer, runtime per-stop
        # examiner, dashboard, SPA) expect.
        receipt_payload = combine_split_bindings(receipt_payload)

        # Prebake snap: when the reasoner binds the target to a SAM
        # detection that the runtime graph already linked to a
        # prebake building (CityRefer/OSM ground-truth footprint),
        # swap the target's feature_id to the prebake. Uses
        # ``MapObject.matched_prebake_id`` computed at Stage 1.5
        # ingest; no IoU recompute needed.
        target_noun = str(stage1.plan.get("target_noun") or "").strip() or None
        feature_index_for_snap: dict = getattr(ctx, "_feature_index", {}) or {}
        receipt_payload, snap_notes = _snap_target_to_prebake(
            receipt_payload,
            feature_index_for_snap,
            target_noun=target_noun,
            rid_tag=rid_tag,
        )
        if snap_notes:
            transcript.append(
                {
                    "stage": "tools",
                    "kind": "prebake_snap",
                    "notes": snap_notes,
                }
            )

        # Back-fill ``evidence_kind`` for any binding the reasoner committed
        # without it. The schema makes the field optional, so a binding
        # can arrive without one;
        # downstream Stage-3 packet shaping needs every binding to carry
        # a kind, so we infer one from feature_index when missing. With
        # multi-candidate resolved bindings, we pick the agent's
        # top-ranked candidate (candidates[0]) as the representative —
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
            "%s stage 2b receipt committed (%d bindings)",
            rid_tag,
            len((receipt_payload or {}).get("bindings") or []),
        )

        return {
            "transcript": transcript,
            "reasoner_messages": list(reasoner.messages),
            "reasoner": reasoner,
            "stage2_receipt": receipt_payload,
            "tour_plan_observations": observations_payload,
            "questions": questions_payload,
            "dropped": False,
            "dropped_reason": None,
        }

    except ReasonerDropped as drop:
        log.warning("%s dropped: %s", rid_tag, drop.reason)
        return {
            "transcript": transcript,
            "reasoner_messages": list(reasoner.messages),
            "reasoner": reasoner,
            "stage2_receipt": receipt_payload,
            "tour_plan_observations": [],
            "questions": [],
            "dropped": True,
            "dropped_reason": drop.reason,
        }


# Neutral alias for callers that aren't the Stage-2 reasoner (e.g. the
# Stage-6a grader). The dispatcher only reads ``append_tool_result`` /
# ``append_repair`` from its first argument, both of which live on
# ``GraderAgent`` as well as ``Reasoner``; nothing in the function
# body is reasoner-specific. Reusing the same body keeps intra-batch
# dedup, the ``did_you_mean`` repair hint, and cross-turn caching in
# lock-step across agents.
_dispatch_tool_calls = _dispatch_reasoner_tool_calls


# ---------------------------------------------------------------------------
# Persistent reasoner per-stop rounds
# ---------------------------------------------------------------------------
#
# The Stage 2 ``Reasoner`` instance stays alive across the whole
# episode. At each tour-stop arrival the runtime hands it a
# stop_decision packet (rendered by
# ``homework_packets.build_stop_decision_packet``) and one round of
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
# vLLM strict tool-call mode enforces the terminal schema, so the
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

    The 5-level ``verdict`` enum matches the existing
    ``submit_high_level_scores`` schema so the reasoner reasons on the
    same axis the examiner and judge both consume. ``evidence``
    is a 1-2 sentence prose snippet citing the atomic / sweep records
    that drove the verdict; the load-bearing field is the prose, not
    the ordinal alone.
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
    list every candidate it has been told about (Stage-2 bindings and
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
    raw_payload: dict
    kind: str = field(default="record_evidence", init=False)

    @property
    def candidates(self) -> tuple[CandidateBelief, ...]:
        """Flat ranked view: leader (rank 0) then alternatives in order."""
        return (self.leader, *self.alternatives)


@dataclass(frozen=True)
class CarryOnReply:
    """No terminal fired this round. The reasoner's current candidate
    list stays in place; the tour proceeds unchanged."""

    note: str = ""
    kind: str = field(default="carry_on", init=False)


AgentReply = RecordEvidenceReply | CarryOnReply


def _capture_terminal_factory(
    on_high_level_scores: Callable[[list[dict]], None] | None = None,
) -> tuple[dict, dict]:
    """Build a (captured, extra_dispatch) pair for the per-stop terminal.

    ``captured`` is mutated by the dispatch callbacks; the caller reads
    it after the dispatch round to decide whether the terminal fired.

    ``submit_high_level_scores`` is a non-terminal tool: the dispatch
    records the scores via ``on_high_level_scores`` (if provided) and
    acknowledges. The reasoner continues until it fires the real terminal
    or carries on.
    """
    captured: dict = {"terminal": None, "args": None, "high_level_scores": []}

    def _capture_record_evidence(args: dict) -> dict:
        captured["terminal"] = "record_evidence"
        captured["args"] = args
        return {"acknowledged": True}

    def _capture_high_level(args: dict) -> dict:
        raw_scores = args.get("scores") if isinstance(args, dict) else None
        if not isinstance(raw_scores, list):
            return {
                "acknowledged": True,
                "n_scores": 0,
                "note": "scores field missing or not a list",
            }
        accepted: list[dict] = []
        for entry in raw_scores:
            if not isinstance(entry, dict):
                continue
            accepted.append(dict(entry))
        captured["high_level_scores"].extend(accepted)
        if accepted and on_high_level_scores is not None:
            try:
                on_high_level_scores(accepted)
            except Exception:  # noqa: BLE001
                log.warning(
                    "on_high_level_scores callback raised; scores recorded "
                    "on captured but not persisted"
                )
        return {"acknowledged": True, "n_scores": len(accepted)}

    extra_dispatch = {
        "record_evidence": _capture_record_evidence,
        "submit_high_level_scores": _capture_high_level,
    }
    return captured, extra_dispatch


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
    tool_history: _StageToolHistory | None = None,
    dispatch_history: _DispatchHistory | None = None,
    grounded_fids: set[str] | None = None,
    valid_leaf_ids: set[str] | None = None,
    id_remap: dict[str, str] | None = None,
    allow_high_level_scores: bool = True,
    on_high_level_scores: Callable[[list[dict]], None] | None = None,
    max_tool_turns: int = 8,
    rid_tag: str = "h?",
    transcript: list[dict] | None = None,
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
    if tool_history is None:
        tool_history = _StageToolHistory()
    if dispatch_history is None:
        dispatch_history = _DispatchHistory()
    grounded_fids = set(grounded_fids or [])
    valid_leaf_ids = set(valid_leaf_ids or [])
    id_remap = dict(id_remap or {})

    reasoner.append_user(user_message)

    captured, extra_dispatch = _capture_terminal_factory(
        on_high_level_scores=on_high_level_scores
    )
    tools: list[dict] = list(OPENAI_GRAPH_TOOLS)
    tools.append(RECORD_EVIDENCE_TOOL)
    terminal_names: set[str] = {"record_evidence"}
    if allow_high_level_scores:
        # Non-terminal: stays out of terminal_names so dispatch
        # doesn't short-circuit the loop when the reasoner submits scores.
        tools.append(SUBMIT_HIGH_LEVEL_SCORES_TOOL)

    transient_failures = 0
    MAX_ROUND_TRANSIENT = 6
    empty_turns = 0
    MAX_ROUND_EMPTY = 2

    for turn_idx in range(max_tool_turns):
        try:
            with net_meter_stage("stop_round_tools"):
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
            if transcript is not None:
                transcript.append(
                    {
                        "stage": "stop_round",
                        "kind": "transient_error",
                        "attempt": transient_failures,
                        "error": _summarise_exc(exc),
                    }
                )
            if transient_failures >= MAX_ROUND_TRANSIENT:
                return CarryOnReply(note=f"transient_failures: {_summarise_exc(exc)}")
            time.sleep(min(15.0, 0.5 + 2.0 * transient_failures))
            continue

        transient_failures = 0

        if result["kind"] == "tool_call":
            _dispatch_reasoner_tool_calls(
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
                    demotion surfaces in the transcript and runner.log.
                    """
                    fid_raw = str(entry.get("target_fid") or "").strip()
                    if not fid_raw:
                        drops.append({"reason": "empty_target_fid", "role": role})
                        return None
                    fid = id_remap.get(fid_raw, fid_raw)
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
                        qid_raw = str(v.get("question_id") or "").strip()
                        if not qid_raw:
                            continue
                        qid = id_remap.get(qid_raw, qid_raw)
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

                # ``tool_choice="auto"`` does not engage vLLM xgrammar
                # enforcement on tool arguments, so the reasoner can emit a
                # ``record_evidence`` envelope with missing or malformed
                # args (the qwen3_xml parser extracts whatever XML
                # parameters it sees and serialises them verbatim).
                # Backstop both invariants (non-empty rationale, leader
                # object) before parsing. When the call is rejected,
                # revoke the dispatched assistant + tool turn pair from
                # the reasoner's history so the next ``step_tools`` does
                # not re-tokenise the demoted call — the next chat-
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
                    findings = [
                        RepairFinding(
                            kind="missing_leader_or_rationale",
                            offender_id="record_evidence",
                            explanation=(
                                f"has_rationale={bool(rationale)}, "
                                f"has_leader={isinstance(leader_raw, dict)}"
                            ),
                            context={
                                "grounded": list(grounded_summary),
                                "suggested_action_if_any": (
                                    "carry on with a short visible-channel "
                                    "acknowledgement"
                                ),
                            },
                        )
                    ]
                    _commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        transcript=transcript,
                        rid_tag=rid_tag,
                        findings=findings,
                        turn_idx=turn_idx,
                    )
                    captured["terminal"] = None
                    captured["args"] = None
                    continue

                leader = _parse_one_candidate(leader_raw, rank=0, role="leader")
                if leader is None:
                    log.warning(
                        "%s record_evidence demoted: reason=leader_invalid "
                        "| drops=%s grounded_set=%s",
                        rid_tag,
                        drops,
                        grounded_summary,
                    )
                    rejected_leader_fid = ""
                    for d in drops:
                        if d.get("role") == "leader":
                            cand = d.get("target_fid")
                            if isinstance(cand, str):
                                rejected_leader_fid = cand
                            break
                    findings = [
                        RepairFinding(
                            kind="leader_target_fid_not_grounded",
                            offender_id="record_evidence_leader",
                            offender_value=rejected_leader_fid,
                            explanation=(
                                "record_evidence leader rejected; the "
                                "leader's target_fid must be in the "
                                "grounded set"
                            ),
                            context={
                                "grounded": list(grounded_summary),
                                "drops": list(drops),
                            },
                        )
                    ]
                    _commit_record_evidence_repair(
                        reasoner=reasoner,
                        revoked_id=revoked_id,
                        transcript=transcript,
                        rid_tag=rid_tag,
                        findings=findings,
                        turn_idx=turn_idx,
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
                        "%s record_evidence alternative drops: %s | grounded_set=%s",
                        rid_tag,
                        drops,
                        grounded_summary,
                    )

                if transcript is not None:
                    transcript.append(
                        {
                            "stage": "stop_round",
                            "kind": "terminal_record_evidence",
                            "outcome": "ok",
                            "rationale": rationale,
                            "leader_fid": leader.target_fid,
                            "alternative_count": len(alternatives),
                            "drops": drops,
                            "turn_idx": turn_idx,
                        }
                    )
                return RecordEvidenceReply(
                    leader=leader,
                    alternatives=tuple(alternatives),
                    rationale=rationale,
                    raw_payload=args,
                )
            # Graph-tool calls only this turn; continue the loop.
            empty_turns = 0
            continue

        # Text turn (no tool calls). Non-empty text -> CarryOn.
        text = (result.get("content") or "").strip()
        if text:
            if transcript is not None:
                transcript.append(
                    {
                        "stage": "stop_round",
                        "kind": "carry_on_text",
                        "content_head": text[:200],
                        "turn_idx": turn_idx,
                    }
                )
            return CarryOnReply(note=text[:200])

        empty_turns += 1
        cap_reached = empty_turns >= MAX_ROUND_EMPTY
        findings = [
            RepairFinding(
                kind="empty_turn",
                explanation=("no content and no tool_call on the visible channel"),
                context={
                    "suggested_next_action": (
                        "fire ``record_evidence`` with your current best "
                        "ranked candidates, call a graph tool, or commit "
                        "a short visible-channel acknowledgement as carry "
                        "on"
                    ),
                },
            )
        ]
        _stop_empty_policy = RepairPolicy(
            site="stop_empty",
            # MAX_ROUND_EMPTY=2: two informative attempts to drag the
            # reasoner out of <think> before yielding the stop.
            max_attempts=MAX_ROUND_EMPTY,
            template="empty-turn",
            transcript_kind="stop_round_empty",
        )
        record_repair_transcript(
            transcript=transcript,
            policy=_stop_empty_policy,
            attempt=empty_turns,
            findings=findings,
            cap_reached=cap_reached,
        )
        log_repair_event(
            rid_tag=rid_tag,
            policy=_stop_empty_policy,
            attempt=empty_turns,
            findings=findings,
            cap_reached=cap_reached,
        )
        if cap_reached:
            return CarryOnReply(note="empty_turns_capped")
        reasoner.append_repair(
            render_repair_message(policy=_stop_empty_policy, findings=findings)
        )

    return CarryOnReply(note="max_tool_turns_capped")
