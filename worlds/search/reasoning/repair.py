"""The [Repair] turn: what a model reply missed, rendered for the model.

Every site that catches a model-output protocol violation (empty turn,
prose-emitted call, invalid tool name, ungrounded feature id, missing
required field, malformed JSON) collects :class:`RepairFinding` objects
naming the misses and renders them with :func:`render_repair_message`
under its :class:`RepairPolicy`, the template its turns use. Each site's
own loop owns how many repairs it allows (``repair_turns.py`` names them).
A site that dispatched a terminal tool the orchestrator demoted
(``record_evidence``) revokes the assistant and tool-result pair before
the [Repair] turn, so the next step walks a clean history; a site whose
error already lives in a tool result leaves the history alone, the error
itself being informative feedback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


# --------------------------------------------------------------------------
# Public dataclasses
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairFinding:
    """One actionable protocol violation the validator found.

    ``kind`` is a stable short id used for transcript filtering and
    template selection (e.g. ``"leaf_referent_fid_not_grounded"``,
    ``"missing_leader_or_rationale"``, ``"prose_call_hit"``,
    ``"empty_turn"``). ``offender_id`` is the node / observation /
    tool-call id the finding refers to, or ``""`` if none applies.
    ``offender_value`` is the bad value as a string, or ``""`` if the
    field was missing. ``explanation`` is a one-line human-readable
    summary the template can quote verbatim. ``context`` carries
    auxiliary info templates render against (grounded fids, valid leaf
    ids, registered tool names, suggested next action, tool_call_id for
    a revoke hook).
    """

    kind: str
    offender_id: str = ""
    offender_value: str = ""
    explanation: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RepairPolicy:
    """A site's repair policy: the template its [Repair] turns render.

    ``template`` names a renderer in ``_REPAIR_TEMPLATES``; the sentinel
    ``"by-finding"`` picks one per finding kind, for a site whose
    findings differ in shape (a ``record_evidence`` can miss a field or
    cite an ungrounded id).
    """

    template: str


# Map RepairFinding.kind onto template names when policy.template ==
# "by-finding": the kinds the Ask and stop-round sites find.
_FINDING_KIND_TO_TEMPLATE: Mapping[str, str] = {
    "candidate_fid_not_grounded": "ask-grounded-set-mismatch",
    "leaf_referent_fid_not_grounded": "ask-grounded-set-mismatch",
    "target_fid_not_grounded": "ask-grounded-set-mismatch",
    "leader_target_fid_not_grounded": "grounded-set-mismatch",
    "leaf_missing_referent_fid": "missing-required-field",
    "observation_target_unset": "missing-required-field",
    "missing_leader_or_rationale": "missing-required-field",
    "leader_missing_field": "missing-required-field",
}


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


def render_repair_message(
    *,
    policy: RepairPolicy,
    findings: Sequence[RepairFinding],
) -> str:
    """Render the [Repair] body for one repair turn.

    When ``policy.template == "by-finding"`` the findings' kinds select
    the renderer: Ask's grounded-set one when any finding maps to it (it
    lists the missing fields too), else the first finding's. All renderers
    see the full findings list.
    """
    template_name = policy.template
    if template_name == "by-finding":
        if not findings:
            raise ValueError("by-finding template requires at least one finding")
        names = [_FINDING_KIND_TO_TEMPLATE.get(f.kind, "protocol-shape") for f in findings]
        template_name = (
            "ask-grounded-set-mismatch" if "ask-grounded-set-mismatch" in names else names[0]
        )
    renderer = _REPAIR_TEMPLATES.get(template_name)
    if renderer is None:
        raise KeyError(f"unknown repair template: {template_name!r}")
    return renderer(findings)


#: The most fids one repair message lists.
_FID_LIST_CAP = 40


def _fid_list(fids: Sequence[str]) -> str:
    """A fid list for a repair message, capped so a whole block's ids
    never ride one prompt."""
    fids = list(fids)
    if not fids:
        return "(empty)"
    shown = ", ".join(fids[:_FID_LIST_CAP])
    return shown if len(fids) <= _FID_LIST_CAP else f"{shown} (and {len(fids) - _FID_LIST_CAP} more)"


def _grounded_text(findings: Sequence[RepairFinding]) -> str:
    """The grounded fids the findings carry, in their order, then "or any
    id a lookup returns" when a finding's site offers lookups."""
    grounded: list[str] = []
    for f in findings:
        for fid in _as_str_list(f.context.get("grounded")):
            if fid and fid not in grounded:
                grounded.append(fid)
    if any(f.context.get("lookup") for f in findings):
        return f"{_fid_list(grounded)}, or any id a lookup returns" if grounded else "any id a lookup returns"
    return _fid_list(grounded)


def _grounded_and_offending(findings: Sequence[RepairFinding]) -> tuple[str, str]:
    """The grounded fids line and the offending fids, as the two lines a
    grounded-set repair quotes."""
    offending: list[str] = []
    for f in findings:
        if f.offender_value and f.offender_value not in offending:
            offending.append(f.offender_value)
    return _grounded_text(findings), (", ".join(offending) if offending else "(none captured)")


def _render_grounded_set_mismatch(findings: Sequence[RepairFinding]) -> str:
    grounded_text, offending_text = _grounded_and_offending(findings)
    return (
        "Your call referenced feature ids the world does not carry. The "
        "grounded set is every feature id the runtime graph can place: "
        "the map's features and every in-flight detection.\n\n"
        f"Grounded fids: {grounded_text}\n"
        f"Offending fids: {offending_text}\n\n"
        "Every referenced ``feature_id`` must be one of those. Drop the "
        "items that reference an id outside it, or find the id you meant "
        "with ``search_features``. Re-emit the full payload now."
    )


def _render_ask_grounded_set_mismatch(findings: Sequence[RepairFinding]) -> str:
    """Ask's: the plan is held to the ids this Reasoner's own Stage 2
    calls returned, and Ask offers no tool to find another."""
    grounded_text, offending_text = _grounded_and_offending(findings)
    missing = "".join(
        f"\n  - {f.explanation}"
        for f in findings
        if _FINDING_KIND_TO_TEMPLATE.get(f.kind) == "missing-required-field" and f.explanation
    )
    emptied = any(f.kind == "candidate_fid_not_grounded" for f in findings)
    return (
        "Your tour plan cites feature ids your Stage 2 calls did not "
        "return. Every ``feature_id``, ``referent_fid`` and "
        "``target_fid`` must be one of the ids below.\n\n"
        f"Grounded fids: {grounded_text}\n"
        f"Offending fids: {offending_text}\n\n"
        "Drop the items that cite an id outside that list, or cite a "
        "listed id instead."
        + (
            " A binding left with no listed candidate moves to "
            "``unresolved_bindings`` with what you tried."
            if emptied else ""
        )
        + (f" Also fill each missing field:{missing}\n" if missing else " ")
        + "Re-emit the full JSON object now."
    )


def _render_missing_required_field(findings: Sequence[RepairFinding]) -> str:
    lines: list[str] = []
    suggested_action = ""
    for f in findings:
        if f.explanation:
            lines.append(f"  - {f.explanation}")
        elif f.offender_id:
            lines.append(f"  - missing on {f.offender_id}")
        sa = str(f.context.get("suggested_action_if_any") or "").strip()
        if sa and not suggested_action:
            suggested_action = sa
    body = "\n".join(lines) if lines else "  - (no specific field captured)"
    suffix = ""
    if any(f.context.get("grounded") or f.context.get("lookup") for f in findings):
        suffix = "\n\nGrounded fids you can reference: " + _grounded_text(findings)
    if suggested_action:
        suffix += (
            "\n\nIf you cannot fill the missing field cleanly, "
            f"{suggested_action} instead so the prior state stays in "
            "place."
        )
    return (
        "Your last reply is missing a required field. Fix the field(s) "
        "named below and re-emit the payload:\n"
        f"{body}{suffix}"
    )


def _render_empty_turn(findings: Sequence[RepairFinding]) -> str:
    suggested: list[str] = []
    grounded_hint = ""
    for f in findings:
        sa = str(f.context.get("suggested_next_action") or "").strip()
        if sa and sa not in suggested:
            suggested.append(sa)
        gh = str(f.context.get("grounded_hint") or "").strip()
        if gh and not grounded_hint:
            grounded_hint = gh
    if not suggested:
        suggested = ["emit a real tool_call on the visible channel"]
    suggested_text = "; ".join(suggested)
    body = (
        "Your last turn returned no committed output (no text and no "
        "tool_call). Most likely you spent the output budget inside "
        "<think> and ran out before emitting anything on the visible "
        "channel.\n\n"
        f"Cut the thinking short on this next turn. Commit now: "
        f"{suggested_text}."
    )
    if grounded_hint:
        body += f"\n\n{grounded_hint}"
    return body


def _render_protocol_shape(findings: Sequence[RepairFinding]) -> str:
    bullets: list[str] = []
    explanations: list[str] = []
    for f in findings:
        if f.explanation and f.explanation not in explanations:
            explanations.append(f.explanation)
        if not f.offender_id and not f.offender_value:
            # Nothing concrete to point at; the explanation carries the
            # information by itself.
            continue
        label = f.offender_id or f.kind
        snippet = f.offender_value
        if snippet:
            bullets.append(f"  - {label}: {snippet!r}")
        else:
            bullets.append(f"  - {label}")
    header = (
        "\n".join(explanations)
        if explanations
        else (
            "Your last reply violated the call protocol. Re-emit on the "
            "tool_call channel with concrete arguments."
        )
    )
    body = "\n".join(bullets) if bullets else ""
    if body:
        return f"{header}\n\nOffenders:\n{body}"
    return header


def _render_json_malformed(findings: Sequence[RepairFinding]) -> str:
    parser_errors: list[str] = []
    for f in findings:
        if f.explanation and f.explanation not in parser_errors:
            parser_errors.append(f.explanation)
    err_block = "\n".join(parser_errors) if parser_errors else "(no parser detail)"
    return (
        "[Repair pass] Your previous reply was not valid JSON for the "
        "schema. The parser reported:\n\n"
        f"{err_block}\n\n"
        "Reply now with ONLY a corrected JSON object matching the "
        "schema. Common faults to check:\n"
        "  - Internal quote characters inside a string value must be "
        'escaped as \\"; an unescaped quote ends the string early.\n'
        "  - Every key needs surrounding double quotes "
        '("reason": "…" not reason": "…").\n'
        "  - Trailing commas after the last item are not valid JSON; "
        "remove them.\n"
        "  - The whole reply must be one JSON object; no prose, no "
        "markdown fences, no preamble."
    )


_REPAIR_TEMPLATES: Mapping[str, Callable[[Sequence[RepairFinding]], str]] = {
    "grounded-set-mismatch": _render_grounded_set_mismatch,
    "ask-grounded-set-mismatch": _render_ask_grounded_set_mismatch,
    "missing-required-field": _render_missing_required_field,
    "empty-turn": _render_empty_turn,
    "protocol-shape": _render_protocol_shape,
    "json-malformed": _render_json_malformed,
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _as_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [str(item) for item in raw if isinstance(item, str)]
    return []


__all__ = [
    "RepairFinding",
    "RepairPolicy",
    "render_repair_message",
]
