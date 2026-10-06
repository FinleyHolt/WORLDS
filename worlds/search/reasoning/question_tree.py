"""The validators Ask's tour plan passes through (§III-C "Question–viewpoint proposal", Algorithm 1 line 3).

At Ask each Reasoner states the properties that separate its candidates as
yes/no questions about specific graph objects, and the observations that
would answer them. The structured-output grammar pins the plan's shape but
not its meaning, so two deterministic validators run on every commit:

  - :func:`validate_question_tree`, the question forest: leaves (one
    question about one grounded object) under compositions (AND, OR,
    WEIGHTED_AND over their children). It applies :data:`QUESTION_TREE_RULES`
    in order, each a stated rule that drops the nodes breaking it with the
    reason recorded, then prefixes every id with the Reasoner's tag.
  - :func:`clean_observations`, the observations: each names a grounded
    object (or a pose) and the surviving leaves it would answer.

Their drop records are what Ask's grounding repair quotes back to the
Reasoner (``repair_turns.ask_grounding_findings``), and a Reasoner whose
forest keeps no leaf, or whose observations keep none, is dropped.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger(__name__)

#: The closed set of question axes; anything else (``none`` included) reads as ``other``.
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


def coerce_array_arg(raw: Any) -> list:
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


# ---------------------------------------------------------------------------
# The question forest
# ---------------------------------------------------------------------------


@dataclass
class _Forest:
    """The forest mid-validation: the entries as committed, the grounded
    set, the surviving nodes keyed by the Reasoner's own ids (authored
    order), and every drop so far, in the order made."""

    raw: list
    grounded_fids: set[str]
    nodes: dict[str, dict] = field(default_factory=dict)
    drops: list[dict] = field(default_factory=list)

    def drop(self, nid: str, reason: str, **detail: Any) -> None:
        """Remove node ``nid``, recording why."""
        self.drops.append({"id": nid, "reason": reason, **detail})
        self.nodes.pop(nid, None)

    def children_of(self) -> dict[str, list[str]]:
        """Each surviving node's surviving children."""
        children: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for nid, node in self.nodes.items():
            parent = node.get("parent_id")
            if isinstance(parent, str) and parent in children:
                children[parent].append(nid)
        return children


def _entry_defect(entry: Any, nodes: dict[str, dict]) -> tuple[str, dict] | None:
    """Why an entry cannot be a node (the reason and the detail its drop
    record carries), or ``None``."""
    if not isinstance(entry, dict):
        return "non_dict_entry", {"entry": entry}
    nid_raw = entry.get("id")
    if not isinstance(nid_raw, str) or not nid_raw.strip():
        return "missing_id", {"entry": entry}
    nid = nid_raw.strip()
    if nid in nodes:
        return "duplicate_id", {"id": nid}
    if entry.get("kind") not in ("leaf", "composition"):
        return "invalid_kind", {"id": nid}
    text = entry.get("text")
    if not isinstance(text, str) or not text.strip():
        return "missing_text", {"id": nid}
    return None


def _rule_well_formed(forest: _Forest) -> None:
    for idx, entry in enumerate(forest.raw):
        defect = _entry_defect(entry, forest.nodes)
        if defect is not None:
            reason, detail = defect
            forest.drops.append({"index": idx, "reason": reason, **detail})
            continue
        forest.nodes[entry["id"].strip()] = dict(entry)


def _rule_parents_resolve(forest: _Forest) -> None:
    # Resolved against the nodes as this rule starts: a parent this rule
    # drops still resolves for its children (the orphan rule re-roots them).
    valid_ids = set(forest.nodes)
    for nid in list(forest.nodes):
        node = forest.nodes[nid]
        parent_raw = node.get("parent_id")
        if not isinstance(parent_raw, str):
            node["parent_id"] = None
            continue
        parent = parent_raw.strip()
        if not parent or parent.lower() == "null":
            node["parent_id"] = None
        elif parent not in valid_ids:
            forest.drop(nid, "parent_id_unresolved", parent_id=parent)
        else:
            node["parent_id"] = parent


def _rule_acyclic(forest: _Forest) -> None:
    for nid in list(forest.nodes):
        if nid not in forest.nodes:
            continue
        chain: list[str] = []
        seen: set[str] = set()
        cur: str | None = nid
        while cur is not None:
            if cur in seen:
                for victim in chain:
                    forest.drop(victim, "cycle_in_forest")
                break
            if cur not in forest.nodes:
                break
            seen.add(cur)
            chain.append(cur)
            parent = forest.nodes[cur].get("parent_id")
            cur = parent if isinstance(parent, str) else None


def _check_leaf(forest: _Forest, nid: str, node: dict) -> None:
    """A leaf: a grounded referent, an axis from the closed set, the
    non-empty expected SAM classes, the objects to mask (the referent
    first, then the other grounded ids; an ungrounded one is recorded and
    skipped), and no composition fields."""
    ref_raw = node.get("referent_fid")
    ref = ref_raw.strip() if isinstance(ref_raw, str) else ""
    if not ref:
        forest.drop(nid, "leaf_missing_referent_fid")
        return
    if ref not in forest.grounded_fids:
        forest.drop(nid, "leaf_referent_fid_not_grounded", referent_fid=ref)
        return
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
    # renders as polygon outlines for this leaf.
    mask_raw = node.get("objects_to_mask") or []
    mask_in: list[str] = []
    if isinstance(mask_raw, list):
        for m in mask_raw:
            if isinstance(m, str) and m.strip():
                mask_in.append(m.strip())
    mask_clean: list[str] = [ref]
    mask_seen: set[str] = {ref}
    for m in mask_in:
        if m in mask_seen:
            continue
        if m not in forest.grounded_fids:
            forest.drops.append(
                {"id": nid, "reason": "objects_to_mask_unresolved", "fid": m}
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


def _check_composition(forest: _Forest, nid: str, node: dict) -> None:
    """A composition: a rule of AND, OR or WEIGHTED_AND (case-folded); its
    child weights, the non-negative numbers keyed by strings, required for
    WEIGHTED_AND; and no leaf fields."""
    rule_raw = node.get("composition_rule")
    rule = rule_raw.strip().upper() if isinstance(rule_raw, str) else ""
    if rule in {"NONE", ""} or rule not in _QUESTION_COMPOSITION_RULES:
        forest.drop(nid, "composition_missing_or_invalid_rule", composition_rule=rule_raw)
        return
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
        forest.drop(nid, "weighted_and_missing_children_weights")
        return
    node["composition_rule"] = rule
    node["children_weights"] = weights
    # Compositions carry sentinels for the leaf-only fields;
    # downstream consumers treat None and the sentinel forms
    # equivalently.
    node["referent_fid"] = None
    node["objects_to_mask"] = []
    node["attribute_axis"] = None
    node["expected_sam_classes"] = []


_CHECK_BY_KIND: dict[str, Callable[[_Forest, str, dict], None]] = {
    "leaf": _check_leaf,
    "composition": _check_composition,
}


def _rule_fields_fit_the_kind(forest: _Forest) -> None:
    for nid in list(forest.nodes):
        node = forest.nodes[nid]
        _CHECK_BY_KIND[node["kind"]](forest, nid, node)


def _rule_compositions_have_children(forest: _Forest) -> None:
    # Children counted as this rule starts: a composition whose only child
    # is a composition this rule drops keeps its place.
    children = forest.children_of()
    for nid in list(forest.nodes):
        if forest.nodes[nid]["kind"] == "composition" and not children.get(nid):
            forest.drop(nid, "composition_no_children")


def _rule_orphans_are_roots(forest: _Forest) -> None:
    for node in forest.nodes.values():
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent not in forest.nodes:
            node["parent_id"] = None


@dataclass(frozen=True)
class QuestionTreeRule:
    """One rule of the question forest: its name, what it holds the forest
    to, and the pass that applies it."""

    name: str
    purpose: str
    apply: Callable[[_Forest], None]


#: The question forest's rules, in the order they run; each sees only the
#: nodes the rules before it kept.
QUESTION_TREE_RULES: tuple[QuestionTreeRule, ...] = (
    QuestionTreeRule(
        "well_formed",
        "Every node is an object with a non-empty id no earlier node took, a "
        "kind of leaf or composition, and non-empty text; an entry that is "
        "not is dropped by its index.",
        _rule_well_formed,
    ),
    QuestionTreeRule(
        "parents_resolve",
        "A parent_id names a node of the forest; an empty, 'null' or "
        "non-string parent marks a root (the grammar emits '' where the "
        "schema forbids null). A node naming any other parent is dropped.",
        _rule_parents_resolve,
    ),
    QuestionTreeRule(
        "acyclic",
        "No node is its own ancestor: a walk up from a node that revisits one "
        "drops every node it passed, the cycle and the chain into it.",
        _rule_acyclic,
    ),
    QuestionTreeRule(
        "fields_fit_the_kind",
        "A leaf asks about one grounded object (its referent_fid, the object "
        "a stop will look at) on an axis from the closed set; a composition "
        "combines its children by AND, OR or WEIGHTED_AND, the last with "
        "child weights. Each kind's fields are normalised and the other "
        "kind's are cleared.",
        _rule_fields_fit_the_kind,
    ),
    QuestionTreeRule(
        "compositions_have_children",
        "A composition with no child left combines nothing and is dropped.",
        _rule_compositions_have_children,
    ),
    QuestionTreeRule(
        "orphans_are_roots",
        "A node whose parent was dropped becomes a root rather than an orphan.",
        _rule_orphans_are_roots,
    ),
)


def _namespaced(nodes: dict[str, dict], rid_tag: str) -> tuple[list[dict], dict[str, str]]:
    """Every id (and parent id, and child-weight key) prefixed with the
    Reasoner's tag, so forests from different Reasoners never collide."""
    prefix = f"{rid_tag}::"
    id_remap: dict[str, str] = {nid: f"{prefix}{nid}" for nid in nodes}
    clean: list[dict] = []
    for nid, node in nodes.items():
        out = dict(node)
        out["id"] = id_remap[nid]
        parent = out.get("parent_id")
        out["parent_id"] = id_remap.get(parent) if isinstance(parent, str) else None
        if isinstance(out.get("children_weights"), dict):
            out["children_weights"] = {
                id_remap.get(cid, cid): w for cid, w in out["children_weights"].items()
            }
        clean.append(out)
    return clean, id_remap


def validate_question_tree(
    raw: list,
    *,
    grounded_fids: set[str],
    rid_tag: str,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Post-validate the reasoner's ``questions`` forest under
    :data:`QUESTION_TREE_RULES`.

    Returns ``(clean_questions, drop_records, id_remap)``. ``id_remap``
    maps each node's reasoner-authored id to the orchestrator-prefixed
    form (``{rid_tag}::{id}``) used downstream; ``clean_questions``
    carries the surviving nodes with ``id``, ``parent_id`` and the
    child-weight keys rewritten through it. A node a rule rejects lands
    in the drops and the rest of the forest continues; the caller drops
    the whole reasoner when no leaf survives.
    """
    forest = _Forest(raw=coerce_array_arg(raw), grounded_fids=grounded_fids)
    if not forest.raw:
        return [], forest.drops, {}
    for rule in QUESTION_TREE_RULES:
        rule.apply(forest)
    clean, id_remap = _namespaced(forest.nodes, rid_tag)
    if forest.drops:
        log.warning(
            "%s question-tree validator dropped %d nodes: %s",
            rid_tag,
            len(forest.drops),
            [d.get("reason") for d in forest.drops],
        )
    return clean, forest.drops, id_remap


# ---------------------------------------------------------------------------
# The observations
# ---------------------------------------------------------------------------


def _target_fid(entry: dict) -> str | None:
    """The observation's object, or ``None`` for empty and ``"null"``."""
    raw = entry.get("target_fid")
    if isinstance(raw, str):
        tf = raw.strip()
        if tf and tf.lower() != "null":
            return tf
    return None


def _target_pose(entry: dict) -> list[float] | None:
    """The observation's ``[x, y]`` pose when both parse as numbers."""
    raw = entry.get("target_pose")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            return [float(raw[0]), float(raw[1])]
        except (TypeError, ValueError):
            return None
    return None


def _question_ids(
    entry: dict, *, id_remap: dict[str, str], valid_leaf_ids: set[str]
) -> list[str]:
    """The observation's question ids, prefixed through ``id_remap`` and
    kept when they name a surviving leaf, first occurrence only."""
    raw_ids = entry.get("question_ids") or []
    question_ids: list[str] = []
    if not isinstance(raw_ids, list):
        return question_ids
    seen: set[str] = set()
    for qid_raw in raw_ids:
        if not isinstance(qid_raw, str):
            continue
        qid = qid_raw.strip()
        if not qid:
            continue
        remapped = id_remap.get(qid, qid)
        if remapped not in valid_leaf_ids or remapped in seen:
            continue
        seen.add(remapped)
        question_ids.append(remapped)
    return question_ids


def _priority(entry: dict) -> float:
    """The observation's priority in ``[0, 1]``; 0.5 when absent or not a number."""
    raw = entry.get("priority")
    if raw is None:
        priority = 0.5
    else:
        try:
            priority = float(raw)
        except (TypeError, ValueError):
            priority = 0.5
    return max(0.0, min(1.0, priority))


def clean_observations(
    raw: list,
    *,
    grounded_fids: set[str],
    valid_leaf_ids: set[str],
    id_remap: dict[str, str],
    rid_tag: str,
) -> tuple[list[dict], list[dict]]:
    """Post-validate the reasoner's ``observations`` array.

    An observation names its object (``target_fid``, which must be
    grounded) or a pose, and the leaves it would answer: its
    ``question_ids`` are rewritten through ``id_remap`` (reasoner-local
    ids -> reasoner-prefixed ids) and kept when they name a leaf the
    forest kept. An observation with no object and no pose, an ungrounded
    object, or no surviving question drops. Returns
    ``(clean_observations, drop_records)``.
    """
    clean: list[dict] = []
    drops: list[dict] = []
    raw = coerce_array_arg(raw)
    if not raw:
        return clean, drops
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            drops.append({"index": idx, "reason": "non_dict_entry", "entry": entry})
            continue
        target_fid = _target_fid(entry)
        target_pose = _target_pose(entry)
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
        question_ids = _question_ids(entry, id_remap=id_remap, valid_leaf_ids=valid_leaf_ids)
        if not question_ids:
            drops.append({"index": idx, "reason": "empty_question_ids", "entry": entry})
            continue
        clean.append(
            {
                "target_fid": target_fid,
                "target_pose": target_pose,
                "question_ids": question_ids,
                "priority": _priority(entry),
                "intel_target": str(entry.get("intel_target") or "").strip(),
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
