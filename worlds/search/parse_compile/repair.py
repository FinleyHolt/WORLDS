"""Unified reasoner-side repair / retry primitive.

Every site that catches a model-output protocol violation (empty turn,
prose-emitted call, invalid tool name, ungrounded feature id, missing
required field, malformed JSON) routes through one driver here:
``run_with_repairs``. The site supplies three callables and a policy:

  - ``fire(attempt)``: invoke the reasoner (``step_tools`` /
    ``step_structured`` / ``format_to_schema`` / etc.) and return its
    payload.
  - ``validate(payload)``: inspect the payload and return zero or more
    :class:`RepairFinding` objects naming the protocol misses.
  - ``commit_repair(message, attempt)``: deliver the rendered [Repair]
    turn back to the model. For agent-side callers this is a thin
    closure over ``reasoner.append_repair``; for the standalone
    ``format_to_schema_with_repair`` it appends a user message to a
    local conversation list.

Two cross-site rules govern the design:

1. **Revoke is a terminal-site concern.** Sites that dispatched a
   terminal tool the orchestrator demoted (``record_evidence``,
   ``submit_tour_plan``, ``submit_final_target``) revoke the
   assistant + tool-result pair
   before the [Repair] turn so the next ``step_tools`` walks a clean
   history. Sites whose error already lives in a tool-result (graph
   dispatch error, parser error) leave history alone because the error
   itself is informative feedback. The driver exposes an optional
   ``on_repair`` hook; only terminal sites pass one.

2. **Sampling and seed strategy belong to the ``fire`` closure.** The
   driver passes the attempt number; closures decide whether to bump
   seed (``format_to_schema_with_repair`` does;
   ``reasoner.step_tools`` does not).

Each repair iteration writes one structured event into the optional
``transcript`` list with the shape:

    {
        "site": policy.site,
        "transcript_kind": policy.transcript_kind,
        "attempt": int,
        "findings": [
            {"kind", "offender_id", "offender_value",
             "explanation", "context"},
            ...
        ],
        "cap_reached": bool,
    }

This shape is internal to the parse_compile pipeline; the SPA does not
read transcript events today.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

log = logging.getLogger(__name__)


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
    """Per-site retry policy.

    One ``RepairPolicy`` per call site. ``max_attempts`` is the cap
    *within* the driver loop; sites whose outer loop already owns a
    turn budget set ``max_attempts=1`` so the driver fires once per
    outer-loop turn. ``template`` selects the named renderer in
    ``_REPAIR_TEMPLATES``; the sentinel ``"by-finding"`` instructs the
    driver to pick a template per finding kind (used when one site
    surfaces structurally different findings, e.g. per-stop
    ``record_evidence`` returns either ``missing-required-field`` or
    ``grounded-set-mismatch``). ``transcript_kind`` is the canonical
    ``kind`` written into transcript events.
    """

    site: str
    max_attempts: int
    template: str
    transcript_kind: str


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


# Map RepairFinding.kind onto template names when policy.template ==
# "by-finding". Sites that only ever produce one finding kind do not
# need an entry here; they set policy.template directly.
_FINDING_KIND_TO_TEMPLATE: Mapping[str, str] = {
    "leaf_referent_fid_not_grounded": "grounded-set-mismatch",
    "target_fid_not_grounded": "grounded-set-mismatch",
    "leader_target_fid_not_grounded": "grounded-set-mismatch",
    "leaf_missing_referent_fid": "missing-required-field",
    "observation_target_unset": "missing-required-field",
    "missing_leader_or_rationale": "missing-required-field",
    "empty_turn": "empty-turn",
    "prose_call_hit": "protocol-shape",
    "invalid_tool_name": "protocol-shape",
    "duplicate_dispatch": "protocol-shape",
    "stage2a_nudge": "protocol-shape",
    "json_malformed": "json-malformed",
}


def run_with_repairs(
    *,
    fire: Callable[[int], Any],
    validate: Callable[[Any], list[RepairFinding]],
    commit_repair: Callable[[str, int], None],
    policy: RepairPolicy,
    transcript: list[dict] | None = None,
    rid_tag: str = "",
    on_repair: Callable[[list[RepairFinding], int], None] | None = None,
) -> tuple[Any, list[RepairFinding]]:
    """Generic call -> validate -> repair -> re-fire loop.

    Returns ``(last_payload, final_findings)``. ``final_findings`` is
    empty when the payload validated clean; non-empty when the
    ``max_attempts`` cap was reached with the cap-reached payload still
    carrying findings. Callers decide what to do with a capped payload
    (drop, carry on, or pass it through to a deterministic fallback).
    """
    last_payload: Any = None
    last_findings: list[RepairFinding] = []
    for attempt in range(1, policy.max_attempts + 1):
        last_payload = fire(attempt)
        last_findings = list(validate(last_payload))
        if not last_findings:
            return last_payload, []
        cap_reached = attempt >= policy.max_attempts
        record_repair_transcript(
            transcript=transcript,
            policy=policy,
            attempt=attempt,
            findings=last_findings,
            cap_reached=cap_reached,
        )
        log_repair_event(
            rid_tag=rid_tag,
            policy=policy,
            attempt=attempt,
            findings=last_findings,
            cap_reached=cap_reached,
        )
        if cap_reached:
            return last_payload, last_findings
        if on_repair is not None:
            on_repair(last_findings, attempt)
        message = render_repair_message(policy=policy, findings=last_findings)
        commit_repair(message, attempt)
    return last_payload, last_findings


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


def render_repair_message(
    *,
    policy: RepairPolicy,
    findings: Sequence[RepairFinding],
) -> str:
    """Render the [Repair] body for one driver iteration.

    When ``policy.template == "by-finding"`` the first finding's kind
    selects the renderer (and remaining findings are passed in for the
    renderer to quote). All renderers see the full findings list.
    """
    template_name = policy.template
    if template_name == "by-finding":
        if not findings:
            raise ValueError("by-finding template requires at least one finding")
        first_kind = findings[0].kind
        template_name = _FINDING_KIND_TO_TEMPLATE.get(first_kind, "protocol-shape")
    renderer = _REPAIR_TEMPLATES.get(template_name)
    if renderer is None:
        raise KeyError(f"unknown repair template: {template_name!r}")
    return renderer(findings)


def _render_grounded_set_mismatch(findings: Sequence[RepairFinding]) -> str:
    grounded: list[str] = []
    offending: list[str] = []
    for f in findings:
        for fid in _as_str_list(f.context.get("grounded")):
            if fid and fid not in grounded:
                grounded.append(fid)
        if f.offender_value:
            offending.append(f.offender_value)
        elif f.offender_id:
            offending.append(f.offender_id)
    grounded_text = ", ".join(grounded) if grounded else "(empty)"
    offending_text = ", ".join(offending) if offending else "(none captured)"
    return (
        "Your call referenced feature ids that are not in your grounded "
        "set. The grounded set is the union of every ``feature_id`` you "
        "committed in Stage 2 bindings (``resolved_bindings`` and "
        "``unresolved_bindings``), plus any ``detected_*`` mask the "
        "examiner cited as evidence at this stop.\n\n"
        f"Grounded fids: {grounded_text}\n"
        f"Offending fids: {offending_text}\n\n"
        "Every referenced ``feature_id`` must be in the grounded set. "
        "Either add the missing fids to your bindings so they enter the "
        "grounded set, or drop the items that reference them. Re-emit "
        "the full payload now."
    )


def _render_missing_required_field(findings: Sequence[RepairFinding]) -> str:
    lines: list[str] = []
    grounded: list[str] = []
    suggested_action = ""
    for f in findings:
        if f.explanation:
            lines.append(f"  - {f.explanation}")
        elif f.offender_id:
            lines.append(f"  - missing on {f.offender_id}")
        for fid in _as_str_list(f.context.get("grounded")):
            if fid and fid not in grounded:
                grounded.append(fid)
        sa = str(f.context.get("suggested_action_if_any") or "").strip()
        if sa and not suggested_action:
            suggested_action = sa
    body = "\n".join(lines) if lines else "  - (no specific field captured)"
    suffix = ""
    if grounded:
        suffix = "\n\nGrounded fids you can reference: " + ", ".join(grounded)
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
        "channel. Only what you emit after </think> fires.\n\n"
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
        '("transforms": [...] not transforms": [...]).\n'
        "  - Trailing commas after the last item are not valid JSON; "
        "remove them.\n"
        "  - The whole reply must be one JSON object; no prose, no "
        "markdown fences, no preamble."
    )


_REPAIR_TEMPLATES: Mapping[str, Callable[[Sequence[RepairFinding]], str]] = {
    "grounded-set-mismatch": _render_grounded_set_mismatch,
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


def record_repair_transcript(
    *,
    transcript: list[dict] | None,
    policy: RepairPolicy,
    attempt: int,
    findings: Sequence[RepairFinding],
    cap_reached: bool,
) -> None:
    """Append one unified-shape repair event onto ``transcript``.

    Exposed so call sites whose surrounding state machine is more
    complex than ``fire -> validate -> repair`` (most notably the
    Stage 2b grounding gate) can keep their bespoke loop while still
    writing the canonical transcript shape.
    """
    if transcript is None:
        return
    transcript.append(
        {
            "site": policy.site,
            "transcript_kind": policy.transcript_kind,
            "attempt": attempt,
            "findings": [
                {
                    "kind": f.kind,
                    "offender_id": f.offender_id,
                    "offender_value": f.offender_value,
                    "explanation": f.explanation,
                    "context": dict(f.context),
                }
                for f in findings
            ],
            "cap_reached": cap_reached,
        }
    )


def log_repair_event(
    *,
    rid_tag: str,
    policy: RepairPolicy,
    attempt: int,
    findings: Sequence[RepairFinding],
    cap_reached: bool,
) -> None:
    """Emit the canonical structured warning for one repair attempt.

    The cap notation is ``<attempt>/<max_attempts>`` when the driver
    itself owns the retry budget. When ``policy.max_attempts == 1``
    the inner driver is single-shot and an outer loop owns the
    budget; the cap shows as ``<attempt>/-`` to make that explicit
    (the prior format ``<n>/1`` with ``n > 1`` read as a budget
    breach when it was just an outer-loop counter).
    """
    kinds = ",".join(sorted({f.kind for f in findings}))
    if policy.max_attempts == 1:
        cap_repr = f"{attempt}/-"
    else:
        cap_repr = f"{attempt}/{policy.max_attempts}"
    log.warning(
        "%s repair %s %s kinds=%s cap_reached=%s",
        rid_tag or "h?",
        policy.site,
        cap_repr,
        kinds,
        cap_reached,
    )


__all__ = [
    "RepairFinding",
    "RepairPolicy",
    "run_with_repairs",
    "render_repair_message",
    "record_repair_transcript",
    "log_repair_event",
]
