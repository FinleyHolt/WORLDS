"""The end-of-tour Judge (Algorithm 1 line 11).

At tour end the Judge reads every alive Reasoner's latest ranked list (its
pre-flight ranking when it recorded none), the Examiner verdicts and the
neighbours block, and in one thinking + strict json_schema call commits the
target or asks for another pass over the objects it names (up to
``max_extensions``). Its system prompt carries the Chain-of-Draft rail.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from worlds.llm.http import TRANSIENT_CLIENT_STATUSES, chat_completions_raw, reasoner_timeout_s
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.structured_json import parse_structured_json
from worlds.search.reasoning.neighbours_block import NEIGHBOUR_RADIUS_M
from worlds.search.reasoning.packets import for_arm

log = logging.getLogger(__name__)


# The objects a second pass flies over again, one nadir stop centred on
# each. A request naming no object the graph places is answered by the
# forced pass (``SearchLoop.judge_tour_end``).
_VIEWPOINTS_TO_REVISIT: dict[str, Any] = {
    "type": "array",
    "minItems": 0,
    "maxItems": 8,
    "description": (
        "The graph objects to look at again: one stop is appended over each, centred on the "
        "object."
    ),
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["target_fid"],
        "properties": {
            "target_fid": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Feature_id to revisit. Should be a candidate the existing tour did not "
                    "adequately observe, or a graph feature the operator's intel implicates."
                ),
            },
            "rationale": {
                "type": "string",
                "description": (
                    "1 sentence on what this viewpoint would resolve.⟦ Over an object no "
                    "Reasoner asked about, the Examiner grades this sentence at the appended "
                    "stop.|⟧"
                ),
            },
        },
    },
}

# Extensions still allowed: ``terminal`` picks commit or second pass; on a
# second pass ``target_fid`` names the candidate the Judge favours.
_DECISION_SCHEMA_BOTH: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["terminal", "target_fid", "rationale"],
    "properties": {
        "terminal": {
            "type": "string",
            "enum": ["submit_final_target", "request_second_pass"],
        },
        "target_fid": {
            "type": "string",
            "minLength": 1,
            "description": (
                "When terminal=submit_final_target: the chosen target. When "
                "terminal=request_second_pass: the candidate this extension is meant to "
                "disambiguate (the most-likely current candidate the extension would confirm "
                "or refute)."
            ),
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
            "description": (
                "2-4 sentences quoting the specific evidence that decided the call. For "
                "submit_final_target name the predicates passed and the sibling candidates "
                "ruled out. For request_second_pass name the predicate(s) the current "
                "evidence cannot resolve and which viewpoint would close them."
            ),
        },
        "viewpoints_to_revisit": _VIEWPOINTS_TO_REVISIT,
        "reason": {
            "type": "string",
            "description": (
                "Free-form short reason for request_second_pass; ignored when "
                "terminal=submit_final_target."
            ),
        },
    },
}

# Forced-commit pass: only submit_final_target.
_DECISION_SCHEMA_FORCED: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["terminal", "target_fid", "rationale"],
    "properties": {
        "terminal": {
            "type": "string",
            "enum": ["submit_final_target"],
        },
        "target_fid": {"type": "string", "minLength": 1},
        "rationale": {"type": "string", "minLength": 1},
    },
}


def build_forced_commit_schema(groundable_fids: list[str]) -> dict[str, Any]:
    """Forced-commit schema whose ``target_fid`` is the closed enum
    ``groundable_fids``, for the constrained re-judge. An empty list would
    be unsatisfiable, so it returns the plain forced schema.
    """
    fids = sorted({f for f in groundable_fids if isinstance(f, str) and f})
    if not fids:
        return _DECISION_SCHEMA_FORCED
    schema = copy.deepcopy(_DECISION_SCHEMA_FORCED)
    schema["properties"]["target_fid"] = {"type": "string", "enum": fids}
    return schema


_JUDGE_SYSTEM_PROMPT = f"""\
You are the end-of-tour judge. The drone has finished a tour of
every candidate the Reasoners proposed. For each alive reasoner you
see its latest record_evidence (a ranked candidate list with
per-question ordinal verdicts and evidence sentences; a later one
overwrites an earlier one), or its preflight ranking when it recorded
none. You also have ⟦the runtime examiner verdicts from
the drone's tour-stop checks and |⟧the Structured World State neighbours
block (every SAM-detected or prebake feature within {NEIGHBOUR_RADIUS_M:g} m of each
candidate).

Your job is to choose the operator's target across reasoners, OR to
request additional viewpoints when the evidence genuinely cannot
disambiguate.

Precedence (read in this order):

  OPERATOR INTEL: the verbatim instruction. Every clause matters.
  REASONERS' READING: the target noun and habitat each alive reasoner
    read in the intel.
  ALIVE HYPOTHESES' RANKED CANDIDATE LISTS: each reasoner's full
    ordered list with per-question ordinal verdicts and evidence. A
    fid appearing at rank 0 across multiple reasoners is a strong
    signal; a fid only one reasoner ranks at the top is weaker.
    Higher-rank entries name the candidates the reasoner considered and
    DEMOTED — read those rationales too; the reasoner may have demoted
    the actual target.
⟦  RUNTIME EXAMINER VERDICTS: per-candidate checks fired at tour
    stops. These are direct evidence from the objects the drone
    inspected, including predicate pass/fail/unknown lists, confidence,
    crop/tool counts, and reasoning. Use them to arbitrate between
    same-class candidates, especially when a reasoner demoted a
    candidate whose examiner predicates passed.
|⟧  RUNTIME NEIGHBOURS: graph nodes within {NEIGHBOUR_RADIUS_M:g} m of each candidate.
    Bearings are degrees clockwise from north.
    Use this to evaluate operator-intel clauses the reasoners did not
    author as questions ("south of the red cars on Willmore Road" —
    the reasoner's leaf list rarely includes the cars, but the SAM
    detections + prebake road / building features appear here).

Decision rule:

  - Match the operator's TARGET TYPE first. The operator names what
    they are looking for (a building, a parking lot, a car, a person).
    Commit the candidate whose actual type IS that thing. When the
    operator's target is a discrete object (a vehicle, a person, a piece
    of equipment) and a runtime detection of that object exists, that
    detection IS the target — commit it. The map feature it sits on (a
    lot, a road, a plaza) is the object's LOCATION, not the object, so
    do NOT commit the larger map feature just because more reasoners
    named it; the place is where the object is, the detection is what
    the operator asked for. This is not a preference for runtime nodes
    in general — it is matching the candidate to the operator's stated
    target. When the operator's target is itself a place or structure,
    commit the matching map feature as usual.
  - Check the neighbours block before committing. When the chosen
    rank-0 fid has a same-class neighbour within the radius, ask
    whether the operator's clauses fit that neighbour better. If
    yes, EITHER submit_final_target on the neighbour (when the
    evidence already covers it) OR request_second_pass with
    viewpoints on the neighbour.
  - If one fid wins rank-0 across most reasoners AND no neighbour
    fact contradicts it, submit_final_target on that fid.
  - If the evidence genuinely does not resolve the choice (a
    candidate at rank 0 was never observed, OR the neighbours block
    surfaces a plausible alternate building the reasoners did not
    visit), request_second_pass naming the target_fid of each object
    a second look would resolve.

When request_second_pass is not available (extension cap reached),
submit_final_target is your only option. Pick the candidate whose
evidence is least bad.

Reply with the JSON object the schema requires, after </think>.
Reasoning prose stays inside the schema's ``rationale`` field —
NEVER leave it empty; quote the verdict or the evidence sentence
that decided the call.

Concise reasoning. Keep each thinking step to a short draft (~5
words), reach a decision quickly, then emit the JSON. The JSON must
come AFTER </think>; do NOT include any JSON inside the thinking
span.
"""


@dataclass
class JudgeBlocks:
    """The prompt blocks the Judge reads."""

    operator_intel: str
    #: Each alive Reasoner's reading of the instruction, by rid: its
    #: receipt's target noun and habitat.
    reasoners_reading: dict[int, str]
    alive_reasoner_candidates: dict[int, list[dict[str, Any]]]
    neighbours_block: str
    runtime_examiner_verdicts: list[dict[str, Any]] = field(default_factory=list)
    #: False in the no-Examiner arm, which the verdict block then states.
    examiner_enabled: bool = field(kw_only=True)


def build_judge_user_message(
    blocks: JudgeBlocks,
    *,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
    commit_one_of: list[str] | None = None,
) -> str:
    """Render the Judge's user turn. ``commit_one_of`` (the constrained
    re-judge's closed set) replaces the extension count in the policy
    block."""
    parts: list[str] = []
    parts.append("OPERATOR INTEL (verbatim):")
    parts.append(f"  {blocks.operator_intel.strip() or '(empty)'}")
    parts.append("")
    parts.append("REASONERS' READING:")
    if not blocks.reasoners_reading:
        parts.append("  (empty)")
    for rid in sorted(blocks.reasoners_reading):
        parts.append(f"  r{rid}: {blocks.reasoners_reading[rid].strip() or '(empty)'}")
    parts.append("")
    parts.append(
        "ALIVE HYPOTHESES' RANKED CANDIDATE LISTS "
        "(rank 0 is the reasoner's best, higher ranks are weaker "
        "alternatives it considered. A list tagged [preflight "
        "resolution] is the reasoner agent's justified ranking from "
        "its pre-flight tour plan, because it committed no runtime "
        "record_evidence this tour; the per-candidate text is its "
        "resolution justification. (co-equal) marks a candidate the "
        "agent judged indistinguishable from the one above it):"
    )
    if not blocks.alive_reasoner_candidates:
        parts.append("  (no reasoner recorded any candidate this tour)")
    for rid in sorted(blocks.alive_reasoner_candidates):
        cands = blocks.alive_reasoner_candidates[rid]
        if not cands:
            parts.append(f"  r{rid}: (no candidate ranking available)")
            continue
        is_preflight = any((c.get("source") == "preflight_resolution") for c in cands)
        tag = " [preflight resolution]" if is_preflight else ""
        parts.append(f"  r{rid}:{tag}")
        for c in sorted(cands, key=lambda x: int(x.get("rank") or 0)):
            fid = c.get("target_fid") or "(?)"
            rank = int(c.get("rank") or 0)
            prose = (c.get("prose_belief") or "").strip()
            co_eq = " (co-equal)" if c.get("co_equal_with_prev") else ""
            parts.append(f"    rank={rank} fid={fid}{co_eq} :: {prose}")
            verdicts = c.get("question_verdicts") or []
            if not verdicts and not is_preflight:
                parts.append("      per-question verdicts: (none committed)")
            for v in verdicts:
                qid = (v.get("question_id") or "").strip()
                verdict = (v.get("verdict") or "").strip()
                evidence = (v.get("evidence") or "").strip()
                parts.append(f"      {qid}: {verdict} :: {evidence}")
    parts.append("")

    parts.append("RUNTIME EXAMINER VERDICTS (tour-stop candidate checks):")
    if not blocks.examiner_enabled:
        parts.append(
            "  (this arm runs no runtime examiner: perception reaches you as "
            "the reasoners' evidence and the RUNTIME NEIGHBOURS block)"
        )
    elif not blocks.runtime_examiner_verdicts:
        parts.append("  (no runtime examiner verdicts archived this tour)")
    for v in blocks.runtime_examiner_verdicts:
        parts.append(
            f"  candidate {v['candidate_fid']} @ {v['stop_id']}: "
            f"confidence={v['confidence']:.2f} "
            f"tool_turns={v['n_tool_turns']} crops={v['n_crops']}"
        )
        qids = [str(q) for q in v["question_ids"] if str(q)]
        if qids:
            parts.append(f"    question_ids: {qids}")
        questions = [str(q) for q in v["questions"] if str(q)]
        if questions:
            parts.append("    required predicates:")
            for q in questions:
                parts.append(f"      - {q}")
        parts.append(f"    passed: {list(v['predicates_passed'])}")
        parts.append(f"    failed: {list(v['predicates_failed'])}")
        parts.append(f"    unknown: {list(v['predicates_unknown'])}")
        if v.get("satisfying_fid"):
            parts.append(
                f"    satisfying_fid: {v['satisfying_fid']} "
                "(the examiner names this object as the operator's target)"
            )
        reasoning = v["reasoning"].strip()
        if reasoning:
            parts.append(f"    reasoning: {reasoning}")
    parts.append("")

    parts.append("RUNTIME NEIGHBOURS:")
    parts.append(blocks.neighbours_block)
    parts.append("")

    parts.append("EXTENSION POLICY:")
    if commit_one_of is not None:
        parts.append(
            "  submit_final_target is your only option; commit one of the "
            f"listed fids: {', '.join(sorted(set(commit_one_of)))}."
        )
    elif allow_extension:
        remaining = max_extensions - extensions_so_far
        parts.append(
            f"  Extensions used: {extensions_so_far}/{max_extensions}. "
            f"{remaining} request_second_pass "
            f"{'remains. Use it' if remaining == 1 else 'remain. Use them'} only when "
            f"one or two more observations would genuinely change your "
            f"read."
        )
    else:
        parts.append(
            f"  Extension cap reached ({extensions_so_far}/{max_extensions}). "
            f"submit_final_target is your only option; pick the candidate "
            f"whose evidence is least bad."
        )
    parts.append("")

    if allow_extension:
        parts.append(
            "Decide. Reply with exactly the structured object the schema "
            "requires. The ``terminal`` field must be one of "
            "``submit_final_target`` or ``request_second_pass``; the "
            "other-terminal fields stay empty when not applicable."
        )
    else:
        parts.append(
            "Decide. Reply with exactly the structured object the schema "
            "requires (terminal must be ``submit_final_target``)."
        )
    return "\n".join(parts)


def _bound_blocks_for_budget(
    blocks: JudgeBlocks,
    *,
    model: str,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
    commit_one_of: list[str] | None = None,
) -> JudgeBlocks:
    """Trim the oldest Examiner verdicts and the neighbours block until the
    prompt fits ``EndpointSpec.input_budget``; an oversize prompt would 400
    on every repair and fall to the ladder. The candidate lists, which the
    ladder reads, are never trimmed.
    """
    from worlds.llm.endpoint_spec import spec
    from worlds.search.llm.compactor import estimate_input_tokens

    cap = spec().input_budget

    def _tokens(b: JudgeBlocks) -> int:
        messages = [
            {"role": "system", "content": for_arm(_JUDGE_SYSTEM_PROMPT, b.examiner_enabled)},
            {
                "role": "user",
                "content": build_judge_user_message(
                    b,
                    allow_extension=allow_extension,
                    extensions_so_far=extensions_so_far,
                    max_extensions=max_extensions,
                    commit_one_of=commit_one_of,
                ),
            },
        ]
        return estimate_input_tokens(messages, model=model)

    est = _tokens(blocks)
    if est <= cap:
        return blocks

    examiner = list(blocks.runtime_examiner_verdicts)
    neighbours = blocks.neighbours_block
    n_examiner0 = len(examiner)
    for _ in range(16):
        trial = replace(
            blocks,
            runtime_examiner_verdicts=examiner,
            neighbours_block=neighbours,
            examiner_enabled=blocks.examiner_enabled,
        )
        est = _tokens(trial)
        if est <= cap:
            log.info(
                "judge prompt bounded to ~%s tok (cap %d): kept "
                "%d/%d examiner verdicts, neighbours=%d chars",
                est,
                cap,
                len(examiner),
                n_examiner0,
                len(neighbours),
            )
            return trial
        # Each pass drops ~a third of the oldest verdicts and halves an
        # oversize neighbours block, so either dominating block converges.
        trimmed = False
        if len(examiner) > 1:
            examiner = examiner[max(1, len(examiner) // 3) :]
            trimmed = True
        if len(neighbours) > 2000:
            neighbours = (
                neighbours[: max(2000, len(neighbours) // 2)]
                + "\n  (neighbours truncated to fit context window)"
            )
            trimmed = True
        if not trimmed:
            break
    log.warning(
        "judge prompt still ~%s tok after trimming (cap %d); relying "
        "on the 400->ladder fallback if it overflows",
        est,
        cap,
    )
    return replace(
        blocks,
        runtime_examiner_verdicts=examiner,
        neighbours_block=neighbours,
        examiner_enabled=blocks.examiner_enabled,
    )


# ---------------------------------------------------------------------------
# The Judge's structured call
# ---------------------------------------------------------------------------


def _json_repair(parser_error: str) -> str:
    """The Judge's repair turn for a reply that does not parse: the
    parser's complaint and the faults to check."""
    return (
        "[Repair pass] Your previous reply was not valid JSON for the "
        "schema. The parser reported:\n\n"
        f"{parser_error or '(no parser detail)'}\n\n"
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


#: The attempts ``_structured_call_with_repair`` makes, the first and its
#: repairs, before the last parse error raises.
_REPAIR_ATTEMPTS = 8


def _structured_call_with_repair(
    *,
    vllm_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    schema: dict,
    timeout: float,
) -> dict:
    """The Judge's thinking + strict json_schema call against ``schema``.

    The grammar can still leak an unescaped inner quote or a malformed key,
    so an empty or non-JSON answer gets a ``[Repair]`` turn quoting the
    parser's complaint (a blind re-run tends to repeat the failure). Raises
    the last ``ValueError`` after ``_REPAIR_ATTEMPTS``; any other exception
    raises immediately.
    """
    attempt_messages = list(messages)
    for attempt in range(1, _REPAIR_ATTEMPTS + 1):
        site = f"judge#attempt={attempt}"
        try:
            resp = chat_completions_raw(
                vllm_url,
                api_key,
                timeout=timeout,
                model=model,
                messages=attempt_messages,
                **thinking_sampling_kwargs(temperature=1.0),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "judge_decision", "schema": schema, "strict": True},
                },
                transport_kind="judge",
            )
            choice = resp.choices[0]
            text = choice.message.content or ""
            if not text.strip():
                raise ValueError(f"{site}: empty content (finish_reason={choice.finish_reason})")
            try:
                return parse_structured_json(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"{site}: non-JSON content: {e}; text={text[:500]!r}") from e
        except ValueError as exc:
            if attempt == _REPAIR_ATTEMPTS:
                raise
            attempt_messages = list(messages) + [{"role": "user", "content": _json_repair(str(exc))}]
    raise AssertionError("unreachable: the last attempt returns or raises")


def run_judge(
    *,
    blocks: JudgeBlocks,
    vllm_url: str,
    api_key: str,
    model: str,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
    forced_target_enum: list[str] | None = None,
) -> dict[str, Any] | None:
    """One Judge call: a dict with ``terminal`` and its payload, or ``None``
    when the model gives no valid answer (unparseable through the repairs,
    a 4xx refusal, or a terminal the schema did not offer), whereupon the
    caller's fallback ladder answers. Anything else raises, so a transport
    outage lands ``infra`` and a bug lands ``crashed``.

    ``forced_target_enum`` makes it the constrained re-judge: ``terminal``
    locked to ``submit_final_target`` and ``target_fid`` to that enum.
    """
    if forced_target_enum is not None:
        schema = build_forced_commit_schema(forced_target_enum)
    elif allow_extension:
        schema = _DECISION_SCHEMA_BOTH
    else:
        schema = _DECISION_SCHEMA_FORCED
    # The constrained re-judge's closed set, as its schema states it
    # (empty when nothing grounds: the schema is then the plain forced one).
    commit_one_of = (
        schema["properties"]["target_fid"].get("enum") if forced_target_enum is not None else None
    )
    try:
        blocks = _bound_blocks_for_budget(
            blocks,
            model=model,
            allow_extension=allow_extension,
            extensions_so_far=extensions_so_far,
            max_extensions=max_extensions,
            commit_one_of=commit_one_of,
        )
        user_message = build_judge_user_message(
            blocks,
            allow_extension=allow_extension,
            extensions_so_far=extensions_so_far,
            max_extensions=max_extensions,
            commit_one_of=commit_one_of,
        )
        messages = [
            {"role": "system", "content": for_arm(_JUDGE_SYSTEM_PROMPT, blocks.examiner_enabled)},
            {"role": "user", "content": user_message},
        ]
        parsed = _structured_call_with_repair(
            vllm_url=vllm_url,
            api_key=api_key,
            model=model,
            messages=messages,
            schema=for_arm(schema, blocks.examiner_enabled),
            timeout=reasoner_timeout_s(),
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status >= 500 or status in TRANSIENT_CLIENT_STATUSES:
            raise
        log.warning("judge request refused (%d); no answer", status)
        return None
    except ValueError as exc:  # unparseable through the repair turns: the ladder answers
        log.warning("judge answer unparseable after its repairs: %s", exc)
        return None

    terminal = str(parsed.get("terminal") or "").strip()
    if terminal == "submit_final_target":
        return {
            "terminal": "submit_final_target",
            "target_fid": str(parsed.get("target_fid") or "").strip(),
            "rationale": str(parsed.get("rationale") or "").strip(),
        }
    if terminal == "request_second_pass" and allow_extension:
        return {
            "terminal": "request_second_pass",
            "target_fid": str(parsed.get("target_fid") or "").strip(),
            "rationale": str(parsed.get("rationale") or "").strip(),
            "viewpoints_to_revisit": list(parsed.get("viewpoints_to_revisit") or []),
            "reason": str(parsed.get("reason") or "").strip(),
        }
    log.warning(
        "judge: unrecognised terminal %r (allow_extension=%s); no answer",
        terminal,
        allow_extension,
    )
    return None


def rank0_consensus(blocks: JudgeBlocks) -> str:
    """The fid that wins rank 0 across the most alive reasoners, or ``""``
    when no reasoner ranks anything. Ties go to the larger
    strongly_supports count, then to the lowest reasoner id at rank 0,
    then lexicographically.
    """
    by_rid = blocks.alive_reasoner_candidates
    rank0_counts: dict[str, int] = {}
    for cands in by_rid.values():
        fid = next((str(c.get("target_fid") or "") for c in cands or [] if c.get("rank") == 0), "")
        if fid:
            rank0_counts[fid] = rank0_counts.get(fid, 0) + 1
    if not rank0_counts:
        return ""

    def _strong_count(fid: str) -> int:
        return sum(
            v.get("verdict") == "strongly_supports"
            for cands in by_rid.values()
            for c in cands or []
            if str(c.get("target_fid") or "") == fid
            for v in c.get("question_verdicts") or []
        )

    def _lowest_rid(fid: str) -> int:
        return min(
            int(rid)
            for rid, cands in by_rid.items()
            if any(c.get("rank") == 0 and str(c.get("target_fid") or "") == fid for c in cands or [])
        )

    return min(rank0_counts, key=lambda f: (-rank0_counts[f], -_strong_count(f), _lowest_rid(f), f))


__all__ = [
    "JudgeBlocks",
    "build_judge_user_message",
    "rank0_consensus",
    "run_judge",
]
