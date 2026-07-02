"""Deterministic Stage-2 receipt validators.

What lives here:
  - ``validate_resolution_receipt``: schema check on the Stage-2
    submit_resolution_receipt payload.
  - ``repair_receipt_against_tool_history``: post-hoc repair of a
    receipt against the live tool-call cache, so unrecognised ids are
    resolved to the right binding before downstream consumers see
    them.
  - ``snap_target_to_prebake``: swap a SAM-detection target id for the
    matched prebake (CityRefer / OSM) feature id when the runtime
    graph saw both.
  - ``receipt_unresolved_names``: enumerate the receipt's unresolved
    binding names for the orchestrator's retry packet.
  - ``format_receipt``: human-readable receipt rendering for logs.
  - ``_parse_ids_token``: pull the raw id tokens out of a
    ``features:ids=`` source string (used by
    ``worlds/bench/feature_tour.py``).
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage-2 resolution-receipt schema validation
# ---------------------------------------------------------------------------


def snap_target_to_prebake(
    receipt: Any,
    feature_index: dict,
    *,
    target_noun: str | None = None,
    rid_tag: str = "",
) -> tuple[Any, list[str]]:
    """Snap target candidates from SAM detections to their pre-computed
    prebake links.

    CityRefer ships ground-truth OSM footprints for every annotated
    building. The world-state runtime graph already links each
    ``detected_<N>`` SAM mask to its matching prebake feature at
    ingest time via geometric bbox-IoU overlap, exposed as
    ``MapObject.matched_prebake_id`` (see ``world_state.graph.runtime``).
    ``_augment_index_with_detected`` surfaces it into
    ``feature_index[detected_<N>]["feature"]["matched_prebake_id"]``.

    Walks the target binding's candidates list. For every ``detected_<N>``
    candidate that has a prebake match, swap the candidate's
    ``feature_id`` to the prebake: the prebake polygon is geometric
    ground truth. Two SAM candidates that map to the same prebake
    collapse to one entry at the first-seen rank, keeping that
    candidate's ``reason`` and ``co_equal_with_prev``. Candidates whose
    SAM mask has no prebake match (or whose prebake id is missing from
    the feature_index) stay put. The reasoner agent's ordering is
    preserved.

    Acts only on the target binding (matched by ``name == target_noun``
    when given, else the first resolved binding with at least one
    ``detected_*`` candidate). Returns ``(receipt, log_notes)``.
    Mutates the receipt in place.
    """
    notes: list[str] = []
    if not isinstance(receipt, dict):
        return receipt, notes
    bindings = receipt.get("bindings") or []
    if not isinstance(bindings, list):
        return receipt, notes

    target_b = None
    for b in bindings:
        if not isinstance(b, dict):
            continue
        if target_noun is not None and b.get("name") != target_noun:
            continue
        if b.get("status") != "resolved":
            continue
        candidates = b.get("candidates") or []
        if not isinstance(candidates, list):
            continue
        if any(
            isinstance(c, dict)
            and isinstance(c.get("feature_id"), str)
            and c["feature_id"].startswith("detected_")
            for c in candidates
        ):
            target_b = b
            break
    if target_b is None:
        return receipt, notes

    candidates = list(target_b.get("candidates") or [])
    snapped_pairs: list[tuple[str, str]] = []  # (detected_fid, prebake_fid)
    merged: dict[str, dict] = {}
    order: list[str] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        fid = c.get("feature_id")
        if not isinstance(fid, str) or not fid.strip():
            continue
        target_fid = fid.strip()
        if target_fid.startswith("detected_"):
            detected_entry = feature_index.get(target_fid)
            feat = (
                detected_entry.get("feature")
                if isinstance(detected_entry, dict)
                else None
            )
            prebake_fid = (
                feat.get("matched_prebake_id") if isinstance(feat, dict) else None
            )
            if (
                isinstance(prebake_fid, str)
                and prebake_fid.strip()
                and prebake_fid.strip() in feature_index
            ):
                pre = prebake_fid.strip()
                snapped_pairs.append((target_fid, pre))
                target_fid = pre
        # Collapse: if we've already seen this final fid, keep the
        # first-seen entry (its rank, reason, co_equal flag) and drop
        # the duplicate. The reasoner agent's order is preserved.
        if target_fid not in merged:
            merged[target_fid] = {
                "feature_id": target_fid,
                "reason": c.get("reason") if isinstance(c.get("reason"), str) else "",
                "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
            }
            order.append(target_fid)

    if not snapped_pairs:
        return receipt, notes

    new_candidates = [merged[fid] for fid in order]
    # A collapsed first candidate cannot be co-equal with a predecessor.
    if new_candidates:
        new_candidates[0]["co_equal_with_prev"] = False

    old_reason = str(target_b.get("reason") or "")
    target_b["candidates"] = new_candidates
    target_b["evidence_kind"] = "sam_confirmed_prebake"
    snap_summary = ", ".join(f"{d}->{p}" for d, p in snapped_pairs)
    snap_note = (
        f" [snapped target candidates to prebake: {snap_summary}; SAM "
        "detections were the reasoner's visual bindings, prebake "
        "footprints are the geometric ground truth used by the painter]"
    )
    target_b["reason"] = (old_reason + snap_note).strip()
    for b in receipt.get("resolved_bindings") or []:
        if not isinstance(b, dict):
            continue
        if b.get("name") != target_b.get("name"):
            continue
        b["candidates"] = new_candidates
        b["evidence_kind"] = "sam_confirmed_prebake"
        b["reason"] = target_b["reason"]
        break

    note = f"target binding snapped: {snap_summary}"
    notes.append(note)
    if rid_tag:
        log.info("%s prebake snap: %s", rid_tag, note)
    else:
        log.info("prebake snap: %s", note)
    return receipt, notes


def _parse_ids_token(source: str) -> list[str]:
    """Pull the raw id tokens out of a ``features:ids=`` source string.

    Splits on ``&`` (hull-join) and ``|`` (parallel) so each individual
    feature id can be checked against the graph independently. Empty
    tokens are dropped.
    """
    body = source[len("features:ids=") :]
    raw = body.replace("|", "&")
    return [t.strip() for t in raw.split("&") if t.strip()]


