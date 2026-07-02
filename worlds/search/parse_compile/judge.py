"""End-of-tour cross-reasoner judge.

The runtime visits every original tour stop. At each stop every alive
reasoner's persistent reasoner commits one ``record_evidence`` payload
that overwrites that reasoner's current ranked candidate list. The
judge runs at tour exhaustion: it sees every alive reasoner's
last ranked list, the full archive of per-anchor MLLM SUBAGENT
observations (per-leaf ordinal answers plus open-vocab scene-scout
prose), the runtime examiner verdicts, the cross-pollination sweep
records, and the runtime ObjectGraph neighbours block. One LLM call
picks the operator's target, or asks for a free-form viewpoint extension (up to
``max_extensions`` returns).

Single-pass call: thinking enabled, response_format JSON schema
strict. The qwen3 reasoning parser routes the ``<think>...</think>``
span into ``message.reasoning_content``; xgrammar engages on the
post-``</think>`` JSON span. Sampling uses
``thinking_sampling_kwargs(temperature=1.0)``. The system prompt
carries a Chain-of-Draft rail (concise short-draft thinking) so the
model commits the JSON quickly.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any

log = logging.getLogger(__name__)


# Two terminals share the prompt; only the tool surface changes between
# the "extension allowed" and "forced commit" passes.
SUBMIT_FINAL_TARGET_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_final_target",
        "description": (
            "Commit the operator's target. The runtime sets "
            "confirmed_target_xy from the runtime graph's world_xy "
            "for this fid and the executor descends."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_fid", "rationale"],
            "properties": {
                "target_fid": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Feature_id of the operator's target. Must "
                        "appear in at least one alive reasoner's "
                        "candidate list, in the MLLM SUBAGENT "
                        "observations archive, OR in the runtime "
                        "examiner verdict archive."
                    ),
                },
                "rationale": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "2-4 sentences naming the specific evidence "
                        "across reasoners that decided the call: which "
                        "candidate lists agreed, which predicates "
                        "passed, which sibling candidates were ruled "
                        "out, and which scene-scout observation "
                        "supported the call."
                    ),
                },
                "runner_up_fid": {
                    "type": "string",
                    "description": (
                        "Optional. Strongest alternative candidate the "
                        "evidence could have supported, or empty when "
                        "no plausible alternative survived."
                    ),
                },
            },
        },
    },
}


REQUEST_SECOND_PASS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "request_second_pass",
        "description": (
            "Request additional viewpoints when the current evidence "
            "cannot disambiguate the candidates. The runtime appends "
            "the requested viewpoints to the tour, the drone flies "
            "the extension, then judge_tour_end fires again. "
            "Use sparingly: only when one or two more observations "
            "would genuinely change your read, not as a hedge."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["viewpoints_to_revisit", "reason"],
            "properties": {
                "viewpoints_to_revisit": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "description": (
                        "Free-form (target_fid, view_intent, "
                        "view_face) tuples the resolver will project "
                        "into concrete drone poses. Same vocabulary "
                        "Stage 2 used for the initial tour."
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
                                    "Feature_id to revisit. Should be "
                                    "a candidate the existing tour "
                                    "did not adequately observe, or a "
                                    "graph feature the operator's "
                                    "intel implicates."
                                ),
                            },
                            "view_intent": {
                                "type": "string",
                                "enum": ["top_down", "side", "any"],
                                "description": (
                                    "Which camera band the missing evidence needs."
                                ),
                            },
                            "view_face": {
                                "type": "string",
                                "enum": [
                                    "north",
                                    "south",
                                    "east",
                                    "west",
                                    "principal",
                                    "any",
                                ],
                                "description": ("Which face of the target to observe."),
                            },
                            "rationale": {
                                "type": "string",
                                "description": (
                                    "1 sentence on what this viewpoint would resolve."
                                ),
                            },
                        },
                    },
                },
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Short summary of why the current evidence is "
                        "insufficient and what the requested viewpoints "
                        "would resolve."
                    ),
                },
            },
        },
    },
}


_SECOND_PASS_SCHEMA: dict[str, Any] = REQUEST_SECOND_PASS_TOOL["function"]["parameters"]

# Viewpoints schema relaxed to ``minItems: 0`` so the BOTH branch can
# leave the array empty when the call committed a target. The runtime
# path that emits ``request_second_pass`` already short-circuits on an
# empty viewpoints list (no extension applied), so this is safe.
_SECOND_PASS_VIEWPOINTS_RELAXED: dict[str, Any] = {
    **_SECOND_PASS_SCHEMA["properties"]["viewpoints_to_revisit"],
    "minItems": 0,
}

# When extensions are still allowed the schema lets the call choose
# between the two terminals via a top-level discriminator field.
# ``rationale`` is required for both branches so the SPA / post-mortem
# always carries the reasoning prose. ``target_fid`` is required (with
# minLength 1) because the runtime falls back to the rank-0 consensus
# when it is empty / unknown anyway, so insisting on a non-empty value
# pushes the judge to commit even on the second_pass branch (it
# can still request extra viewpoints alongside the candidate it
# currently favours).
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
                "When terminal=submit_final_target: the chosen target. "
                "When terminal=request_second_pass: the candidate this "
                "extension is meant to disambiguate (the most-likely "
                "current candidate the extension would confirm or "
                "refute)."
            ),
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
            "description": (
                "2-4 sentences quoting the specific evidence that "
                "decided the call. For submit_final_target name the "
                "predicates passed and the sibling candidates ruled "
                "out. For request_second_pass name the predicate(s) "
                "the current evidence cannot resolve and which "
                "viewpoint would close them."
            ),
        },
        "runner_up_fid": {"type": "string"},
        "viewpoints_to_revisit": _SECOND_PASS_VIEWPOINTS_RELAXED,
        "reason": {
            "type": "string",
            "description": (
                "Free-form short reason for request_second_pass; "
                "ignored when terminal=submit_final_target."
            ),
        },
    },
}

# Forced-commit pass: only submit_final_target is allowed. The schema
# locks the terminal so request_second_pass cannot fire here.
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
        "runner_up_fid": {"type": "string"},
    },
}


def build_forced_commit_schema(groundable_fids: list[str]) -> dict[str, Any]:
    """Forced-commit schema whose ``target_fid`` is a closed enum.

    Used by the reasoned cross-reasoner commit fallback: the
    judge must pick one of the fids the runtime graph can
    actually ground, so neither the VALID-set gate nor an
    ungroundable-fid hallucination can recur on this pass. xgrammar
    strict-mode enforces a top-level string ``enum`` natively on the
    post-``</think>`` JSON span (the same mechanism already in force
    for the ``terminal`` / ``view_intent`` / ``view_face`` enums in
    this module); no grammar change or extra dependency is involved.

    When ``groundable_fids`` is empty the closed enum would be
    unsatisfiable, so the plain ``_DECISION_SCHEMA_FORCED`` shape is
    returned unchanged; the caller deterministic-fallbacks on the
    result anyway.
    """
    fids = sorted({f for f in groundable_fids if isinstance(f, str) and f})
    if not fids:
        return _DECISION_SCHEMA_FORCED
    schema = copy.deepcopy(_DECISION_SCHEMA_FORCED)
    schema["properties"]["target_fid"] = {"type": "string", "enum": fids}
    return schema


def _rationale_is_vacuous(rationale: object) -> bool:
    text = str(rationale or "").strip().lower()
    if not text:
        return True
    compact = re.sub(r"[\s.。…_\\/-]+", "", text)
    if not compact:
        return True
    return compact in {"na", "n/a", "none", "null", "tbd", "todo"}


_ADJUDICATOR_SYSTEM_PROMPT = """\
You are the end-of-tour judge. The drone has finished a tour of
every candidate the parser proposed. Every alive reasoner fired a
record_evidence at each tour stop, committing a ranked candidate list
with per-question ordinal verdicts and evidence sentences. The lists
you see are each reasoner's FINAL view at tour end; earlier stops'
commitments were overwritten by the reasoner when later evidence
arrived. You also have the full MLLM SUBAGENT observations archive
(every per-anchor per-leaf ordinal answer plus the anchor's
open-vocab scene-scout prose), the runtime examiner verdicts from
the drone's tour-stop checks, the runtime ObjectGraph neighbours
block (every SAM-detected or prebake feature within 80 m of each
candidate), and a CROSS-HYPOTHESIS VERDICT DISAGREEMENTS table that
lists every (candidate, question) pair the alive reasoners scored
differently.

Your job is to choose the operator's target across reasoners, OR to
request additional viewpoints when the evidence genuinely cannot
disambiguate.

Precedence (read in this order):

  OPERATOR INTEL: the verbatim instruction. Every clause matters.
  PARSER DECOMPOSITION: the reasoners' reading of the intel.
  CROSS-HYPOTHESIS VERDICT DISAGREEMENTS: every (candidate,
    question) pair where alive reasoners scored different ordinal
    verdicts. These are the load-bearing rows. Resolve each
    disagreement by reading the evidence sentences and the MLLM
    subagent's matching per-leaf answer, then asking which reasoner's
    interpretation matches the visible scene.
  ALIVE HYPOTHESES' RANKED CANDIDATE LISTS: each reasoner's full
    ordered list with per-question ordinal verdicts and evidence. A
    fid appearing at rank 0 across multiple reasoners is a strong
    signal; a fid only one reasoner ranks at the top is weaker.
    Higher-rank entries name the candidates the reasoner considered and
    DEMOTED — read those rationales too; the reasoner may have demoted
    the actual target.
  MLLM SCENE SCOUT: per-anchor per-leaf ordinal answers (5-level
    enum, with a 1-2 sentence evidence and a qualitative confidence
    phrase) AND a 2-4 sentence open-vocab scene description plus
    out-of-class notes plus composition notes. Read the prose
    alongside the reasoner's enum verdicts; both are evidence. The
    scene-scout prose covers content the reasoner's leaf questions do
    not name (signage, vehicles, neighbours, lighting).
  RUNTIME VERIFIER VERDICTS: per-candidate checks fired at tour
    stops. These are direct evidence from the objects the drone
    inspected, including predicate pass/fail/unknown lists, confidence,
    crop/tool counts, and reasoning. Use them to arbitrate between
    same-class candidates, especially when the MLLM scene-scout archive
    is empty or a reasoner demoted a candidate whose examiner predicates
    passed.
  RUNTIME NEIGHBOURS: graph nodes within 80 m of each candidate.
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
    scene-scout prose already covers it) OR request_second_pass
    with viewpoints on the neighbour.
  - Trust the disagreement table. If h0 says "strongly_supports red
    walls on cityref_A" and h1 says "weakly_contradicts red walls on
    cityref_A", the evidence is contested. Read both evidence
    sentences and the MLLM subagent's per-leaf answer on the same
    pair; the side aligned with the subagent's prose wins.
  - If one fid wins rank-0 across most reasoners AND no contested
    verdicts go against it AND the scene-scout prose supports it AND
    no neighbour fact contradicts it, submit_final_target on that
    fid.
  - If the evidence genuinely does not resolve the choice (a
    candidate at rank 0 was never observed from a face the
    operator's clauses require, OR the neighbours block surfaces a
    plausible alternate building the reasoners did not visit, OR every
    contested verdict point goes against the leader),
    request_second_pass with the specific (target_fid, view_intent,
    view_face) tuples that would resolve it.

When request_second_pass is not available (extension cap reached),
submit_final_target is your only option. Pick the candidate whose
evidence is least bad.

Reply ONLY through the structured tool the next turn requests.
Reasoning prose stays inside the schema's ``rationale`` field —
NEVER leave it empty; quote the contested verdict or the scene-scout
sentence that decided the call.

Concise reasoning. Keep each thinking step to a short draft (~5
words), reach a decision quickly, then emit the JSON. The JSON must
come AFTER </think>; do NOT include any JSON inside the thinking
span.
"""


def _collect_verdict_disagreements(
    alive_reasoner_candidates: dict[int, list[dict[str, Any]]],
) -> dict[tuple[str, str], list[tuple[int, str, str]]]:
    """Find (candidate_fid, question_id) pairs where alive reasoners
    disagree on the verdict ordinal.

    Returns a dict keyed by ``(fid, qid)`` mapping to a list of
    ``(h_index, verdict, evidence)`` triples. Pairs with a single
    verdict (or every-reasoner-agrees) are omitted.
    """
    by_pair: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for rid, cands in alive_reasoner_candidates.items():
        for c in cands or []:
            fid = (c.get("target_fid") or "").strip()
            if not fid:
                continue
            for v in c.get("question_verdicts") or []:
                qid = (v.get("question_id") or "").strip()
                verdict = (v.get("verdict") or "").strip()
                evidence = (v.get("evidence") or "").strip()
                if not qid or not verdict:
                    continue
                by_pair.setdefault((fid, qid), []).append((int(rid), verdict, evidence))
    disagreements: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for key, entries in by_pair.items():
        verdicts_set = {e[1] for e in entries}
        if len(verdicts_set) >= 2 and len(entries) >= 2:
            disagreements[key] = entries
    return disagreements


@dataclass
class JudgeBlocks:
    """Container for the prompt blocks the judge reads."""

    operator_intel: str
    parser_decomposition: str
    alive_reasoner_candidates: dict[int, list[dict[str, Any]]]
    mllm_leaf_observations: list[dict[str, Any]]
    neighbours_block: str
    runtime_examiner_verdicts: list[dict[str, Any]] = field(default_factory=list)
    questions_by_reasoner: dict[int, list[dict[str, Any]]] = field(
        default_factory=dict
    )


def build_judge_user_message(
    blocks: JudgeBlocks,
    *,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
) -> str:
    """Render the judge's single user-turn prompt body.

    Block order: OPERATOR INTEL, PARSER DECOMPOSITION, ALIVE
    HYPOTHESES' RANKED CANDIDATE LISTS, CROSS-HYPOTHESIS VERDICT
    DISAGREEMENTS, MLLM SCENE SCOUT, RUNTIME VERIFIER VERDICTS,
    RUNTIME NEIGHBOURS, EXTENSION POLICY, close.
    """
    parts: list[str] = []
    parts.append("OPERATOR INTEL (verbatim):")
    parts.append(f"  {blocks.operator_intel.strip() or '(empty)'}")
    parts.append("")
    parts.append("PARSER DECOMPOSITION (reasoners' reading):")
    parts.append(f"  {blocks.parser_decomposition.strip() or '(empty)'}")
    parts.append("")
    parts.append(
        "ALIVE HYPOTHESES' RANKED CANDIDATE LISTS "
        "(rank 0 is the reasoner's best, higher ranks are weaker "
        "alternatives it considered. A list tagged [preflight "
        "resolution] is the reasoner agent's justified ranking from "
        "Stage-2 resolution because it committed no runtime "
        "record_evidence this tour; the per-candidate text is its "
        "resolution justification. (co-equal) marks a candidate the "
        "agent judged indistinguishable from the one above it):"
    )
    if not blocks.alive_reasoner_candidates:
        parts.append("  (no reasoner recorded any candidate this tour)")
    for rid in sorted(blocks.alive_reasoner_candidates):
        cands = blocks.alive_reasoner_candidates[rid]
        if not cands:
            parts.append(f"  h{rid}: (no candidate ranking available)")
            continue
        is_preflight = any((c.get("source") == "preflight_resolution") for c in cands)
        tag = " [preflight resolution]" if is_preflight else ""
        parts.append(f"  h{rid}:{tag}")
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
    disagreements = _collect_verdict_disagreements(blocks.alive_reasoner_candidates)
    if disagreements:
        parts.append("CROSS-HYPOTHESIS VERDICT DISAGREEMENTS:")
        for (fid, qid), entries in disagreements.items():
            parts.append(f"  ({fid}, {qid}):")
            for rid, verdict, evidence in entries:
                parts.append(f"    h{rid}: {verdict} :: {evidence}")
    else:
        parts.append(
            "CROSS-HYPOTHESIS VERDICT DISAGREEMENTS: "
            "(no contested (candidate, question) pairs)"
        )
    parts.append("")

    parts.append("MLLM EVIDENCE BY ANCHOR (per leaf, prose answers):")
    if not blocks.mllm_leaf_observations:
        parts.append("  (no MLLM observations archived this tour)")
    # Group observations by anchor_fid in first-seen order; within each
    # anchor list leaves in archive order so the most-recent visit per
    # leaf comes last.
    seen_order: list[str] = []
    by_anchor: dict[str, list[dict[str, Any]]] = {}
    for o in blocks.mllm_leaf_observations:
        if not isinstance(o, dict):
            continue
        if o.get("skipped_reason"):
            continue
        fid = str(o.get("anchor_fid") or "")
        if not fid:
            continue
        if fid not in by_anchor:
            seen_order.append(fid)
            by_anchor[fid] = []
        by_anchor[fid].append(o)
    for fid in seen_order:
        leaves = by_anchor[fid]
        parts.append(f"  anchor {fid}: {len(leaves)} leaf-observation(s)")
        for o in leaves:
            spec = o.get("view_spec") or {}
            band = str(spec.get("band", "any"))
            face = str(spec.get("face", "any"))
            qid = str(o.get("leaf_id") or "?")
            q_text = (o.get("question_text") or "").strip()
            stop_label = str(o.get("stop_id") or "?")
            prose = (o.get("prose_answer") or "").strip() or "(no prose)"
            parts.append(f"    leaf {qid} @ stop {stop_label} view={band}/{face}")
            if q_text:
                parts.append(f"      Q: {q_text}")
            parts.append(f"      A: {prose}")
    parts.append("")

    parts.append("RUNTIME VERIFIER VERDICTS (tour-stop candidate checks):")
    if not blocks.runtime_examiner_verdicts:
        parts.append("  (no runtime examiner verdicts archived this tour)")
    for v in blocks.runtime_examiner_verdicts:
        if not isinstance(v, dict):
            continue
        cand = str(
            v.get("candidate_fid") or v.get("target_fid") or v.get("memory_key") or "?"
        )
        stop = str(v.get("stop_id") or "?")
        conf = v.get("confidence")
        try:
            conf_text = f"{float(conf):.2f}"
        except (TypeError, ValueError):
            conf_text = "?"
        n_tool = int(v.get("n_tool_turns") or 0)
        n_crops = int(v.get("n_crops") or 0)
        parts.append(
            f"  candidate {cand} @ {stop}: confidence={conf_text} "
            f"tool_turns={n_tool} crops={n_crops}"
        )
        qids = [str(q) for q in (v.get("question_ids") or []) if str(q)]
        if qids:
            parts.append(f"    question_ids: {qids}")
        questions = [str(q) for q in (v.get("questions") or []) if str(q)]
        if questions:
            parts.append("    required predicates:")
            for q in questions:
                parts.append(f"      - {q}")
        parts.append(f"    passed: {list(v.get('predicates_passed') or [])}")
        parts.append(f"    failed: {list(v.get('predicates_failed') or [])}")
        parts.append(f"    unknown: {list(v.get('predicates_unknown') or [])}")
        reasoning = str(v.get("reasoning") or "").strip()
        if reasoning:
            parts.append(f"    reasoning: {reasoning}")
    parts.append("")

    parts.append("RUNTIME NEIGHBOURS:")
    parts.append(blocks.neighbours_block)
    parts.append("")

    parts.append("EXTENSION POLICY:")
    if allow_extension:
        remaining = max_extensions - extensions_so_far
        parts.append(
            f"  Extensions used: {extensions_so_far}/{max_extensions}. "
            f"{remaining} request_second_pass remain. Use them only when "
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


# Headroom reserved below the deployed context window for the
# judge's own thinking span + structured-JSON output, plus a
# render-vs-tokenizer slack margin. The bound below keeps the rendered
# prompt under (max_model_len - reserve - margin).
_ADJUDICATOR_OUTPUT_RESERVE = 8192
_ADJUDICATOR_PROMPT_MARGIN = 1024


def _bound_blocks_for_budget(
    blocks: JudgeBlocks,
    *,
    model: str,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
) -> JudgeBlocks:
    """Trim the bulkiest judge blocks so the rendered prompt fits
    the deployed context window.

    The Qwen3.6 server runs ``--max-model-len 65536``; a heavy cambridge
    episode at high N can render a judge prompt past that, which
    vLLM rejects with a hard 400 the repair loop cannot clear (identical
    input every attempt), forcing the degraded rank-0 consensus fallback.
    Trimming the oldest MLLM scene-scout visits first, then old runtime
    examiner verdicts, and finally capping the neighbours block keeps
    the reasoned commit alive. The candidate lists are never trimmed,
    so the rank-0 fallback still sees full data. Best-effort: when the
    tokenizer cannot load (offline run), this is identity passthrough
    and the 400->fallback path still protects correctness.
    """
    from worlds.search.llm.compactor import (
        _estimate_input_tokens,
        _resolve_max_model_len,
    )

    cap = (
        _resolve_max_model_len(None)
        - _ADJUDICATOR_OUTPUT_RESERVE
        - _ADJUDICATOR_PROMPT_MARGIN
    )

    def _tokens(b: JudgeBlocks) -> int | None:
        messages = [
            {"role": "system", "content": _ADJUDICATOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_judge_user_message(
                    b,
                    allow_extension=allow_extension,
                    extensions_so_far=extensions_so_far,
                    max_extensions=max_extensions,
                ),
            },
        ]
        return _estimate_input_tokens(messages, model=model)

    est = _tokens(blocks)
    if est is None or est <= cap:
        return blocks

    obs = list(blocks.mllm_leaf_observations)
    examiner = list(blocks.runtime_examiner_verdicts)
    neighbours = blocks.neighbours_block
    n_obs0 = len(obs)
    n_examiner0 = len(examiner)
    for _ in range(16):
        trial = replace(
            blocks,
            mllm_leaf_observations=obs,
            runtime_examiner_verdicts=examiner,
            neighbours_block=neighbours,
        )
        est = _tokens(trial)
        if est is None or est <= cap:
            log.info(
                "judge prompt bounded to ~%s tok (cap %d): kept "
                "%d/%d MLLM obs, %d/%d examiner verdicts, neighbours=%d chars",
                est,
                cap,
                len(obs),
                n_obs0,
                len(examiner),
                n_examiner0,
                len(neighbours),
            )
            return trial
        # Trim both bulky blocks each pass (either can dominate): drop
        # ~a third of the oldest observations, and halve an oversized
        # neighbours block, so a very large prompt converges in a few
        # re-estimates regardless of which block is heaviest.
        trimmed = False
        if len(obs) > 1:
            obs = obs[max(1, len(obs) // 3) :]
            trimmed = True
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
        "on the 400->rank0-consensus fallback if it overflows",
        est,
        cap,
    )
    return replace(
        blocks,
        mllm_leaf_observations=obs,
        runtime_examiner_verdicts=examiner,
        neighbours_block=neighbours,
    )


def run_judge(
    *,
    blocks: JudgeBlocks,
    vllm_url: str,
    api_key: str,
    model: str,
    allow_extension: bool,
    extensions_so_far: int,
    max_extensions: int,
    seed: int | None = None,
    forced_target_enum: list[str] | None = None,
) -> dict[str, Any]:
    """One thinking-mode structured-output call.

    Returns a dict with a ``terminal`` key and the terminal-specific
    payload. On persistent failure falls back to a deterministic
    cross-reasoner rank-0 consensus pick.

    When ``forced_target_enum`` is set the call is a constrained
    forced commit: the schema locks ``terminal`` to
    ``submit_final_target`` and ``target_fid`` to that closed enum so
    the reasoned cross-reasoner fallback can only name a fid the
    runtime graph can ground.
    """
    from worlds.search.parse_compile.reasoner_agent import format_to_schema_with_repair

    # Keep the rendered prompt under the deployed context window so a
    # heavy episode does not 400 and collapse to the rank-0 fallback. The
    # candidate lists (which the fallback reads) are never trimmed.
    blocks = _bound_blocks_for_budget(
        blocks,
        model=model,
        allow_extension=allow_extension,
        extensions_so_far=extensions_so_far,
        max_extensions=max_extensions,
    )
    user_message = build_judge_user_message(
        blocks,
        allow_extension=allow_extension,
        extensions_so_far=extensions_so_far,
        max_extensions=max_extensions,
    )
    messages = [
        {"role": "system", "content": _ADJUDICATOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    if forced_target_enum is not None:
        schema = build_forced_commit_schema(forced_target_enum)
    elif allow_extension:
        schema = _DECISION_SCHEMA_BOTH
    else:
        schema = _DECISION_SCHEMA_FORCED
    consensus_fallback = _rank0_consensus_fallback(blocks)
    try:
        parsed = format_to_schema_with_repair(
            vllm_url=vllm_url,
            api_key=api_key,
            model=model,
            messages=messages,
            schema=schema,
            schema_name="judge_decision",
            timeout=600.0,
            seed=seed,
            site="judge",
            transport_kind="judge",
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("judge call raised: %s", exc)
        return consensus_fallback

    terminal = str(parsed.get("terminal") or "").strip()
    if terminal == "submit_final_target":
        fid = str(parsed.get("target_fid") or "").strip()
        rationale = str(parsed.get("rationale") or "").strip()
        if allow_extension and _rationale_is_vacuous(rationale):
            return {
                "terminal": "request_second_pass",
                "target_fid": fid,
                "reason": (
                    "Judge produced a vacuous final rationale; "
                    "requesting one more observation before committing."
                ),
                "viewpoints_to_revisit": (
                    [
                        {
                            "target_fid": fid,
                            "view_intent": "side",
                            "view_face": "principal",
                            "rationale": (
                                "Refresh discriminating visual evidence "
                                "before final commit."
                            ),
                        }
                    ]
                    if fid
                    else []
                ),
            }
        return {
            "terminal": "submit_final_target",
            "target_fid": fid,
            "rationale": rationale,
            "runner_up_fid": str(parsed.get("runner_up_fid") or "").strip(),
        }
    if terminal == "request_second_pass" and allow_extension:
        return {
            "terminal": "request_second_pass",
            "viewpoints_to_revisit": list(parsed.get("viewpoints_to_revisit") or []),
            "reason": str(parsed.get("reason") or "").strip(),
        }
    log.warning(
        "judge: unrecognised terminal %r (allow_extension=%s); "
        "falling back to rank-0 consensus",
        terminal,
        allow_extension,
    )
    return consensus_fallback


def _rank0_consensus_fallback(blocks: JudgeBlocks) -> dict[str, Any]:
    """Forced-commit fallback when the LLM call fails or returns
    something unparseable. Pick the fid that wins rank-0 across the
    most alive reasoners; break ties by total strongly_supports
    count, then by lowest reasoner_id at rank 0, then
    lexicographically.
    """
    rank0_counts: dict[str, int] = {}
    for cands in blocks.alive_reasoner_candidates.values():
        for c in cands or []:
            if int(c.get("rank") or 99) == 0:
                fid = str(c.get("target_fid") or "")
                if fid:
                    rank0_counts[fid] = rank0_counts.get(fid, 0) + 1
                break
    if not rank0_counts:
        return {
            "terminal": "submit_final_target",
            "target_fid": "",
            "rationale": "<llm raised; fallback found no rank-0 candidate>",
            "runner_up_fid": "",
            "fallback": "no_rank0",
        }
    max_count = max(rank0_counts.values())
    top_fids = {fid for fid, c in rank0_counts.items() if c == max_count}

    def _strong_count(fid: str) -> int:
        n = 0
        for cands in blocks.alive_reasoner_candidates.values():
            for c in cands or []:
                if str(c.get("target_fid") or "") != fid:
                    continue
                for v in c.get("question_verdicts") or []:
                    if v.get("verdict") == "strongly_supports":
                        n += 1
        return n

    if len(top_fids) > 1:
        best_strong = max(_strong_count(f) for f in top_fids)
        top_fids = {f for f in top_fids if _strong_count(f) == best_strong}

    def _lowest_h(fid: str) -> int:
        for rid in sorted(blocks.alive_reasoner_candidates):
            for c in blocks.alive_reasoner_candidates[rid] or []:
                if (
                    int(c.get("rank") or 99) == 0
                    and str(c.get("target_fid") or "") == fid
                ):
                    return int(rid)
        return 10_000

    if len(top_fids) > 1:
        best_h = min(_lowest_h(f) for f in top_fids)
        top_fids = {f for f in top_fids if _lowest_h(f) == best_h}

    chosen = sorted(top_fids)[0] if top_fids else ""
    return {
        "terminal": "submit_final_target",
        "target_fid": chosen,
        "rationale": "<llm raised; fallback by cross-reasoner rank-0 consensus>",
        "runner_up_fid": "",
        "fallback": "rank0_consensus",
    }


__all__ = [
    "JudgeBlocks",
    "REQUEST_SECOND_PASS_TOOL",
    "SUBMIT_FINAL_TARGET_TOOL",
    "build_judge_user_message",
    "run_judge",
]
