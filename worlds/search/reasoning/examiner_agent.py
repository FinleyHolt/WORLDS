"""Per-candidate examiner for the tour-based runtime.

The examiner fires once per tour-stop arrival. Given the candidate
under inspection, the operator's required + expected predicates, the
per-frame SAM attribute votes, and the per-episode memory of previous
verdicts, it returns a :class:`ExaminerVerdict` with predicate-pass /
fail / unknown lists and a target-yes confidence in ``[0, 1]``.

Two pieces make this richer than the prior single-shot structured
call:

  1. **Tool surface.** The examiner issues queries against the same
     one world-state graph the Stage-2 reasoner used (``search_features``,
     ``get_feature_context``; runtime detections are part of that
     provenance-tagged surface). The per-episode ``tool_result_cache``
     is shared with the reasoner, so almost every lookup lands on
     cache-hit; the examiner rarely fires more than 1-3 tool turns.
  2. **Cross-stop memory.** :class:`ExaminerMemory` carries predicate
     confirmations / refutations from prior stops along the same tour.
     Stop N+2 sees "predicate P was confirmed at stop N-2 against
     fid X" and can use that to support an adjacency claim without
     re-issuing the same tool calls.

The bundle's user message is prefix-stable: shared blocks (operator
intel, parser decomposition, memory cache view) sit at the top; the
per-call tail (candidate fid, ROI, SAM attribute votes, predicates)
lands at the bottom. The same APC cache-hit invariant the scout pool
relies on transfers unchanged.

Each call runs on an :class:`ExaminerAgent`: a fresh message history
under the examiner's system prompt, driven through a tool loop and then
one structured verdict.

The examiner never commits a target. Each verdict folds into
:class:`ExaminerMemory`'s per-candidate predicate cache; the
end-of-tour judge (``SearchLoop.judge_tour_end``) reads
that cache alongside every alive reasoner's last ``record_evidence``
to pick the operator's target.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import httpx

from worlds.llm.http import (
    TRANSIENT_CLIENT_STATUSES,
    CallCancelled,
    _chat_completions_raw,
    reasoner_timeout_s,
)
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.structured_json import parse_structured_json
from worlds.search._stage import stage as net_meter_stage
from worlds.search.llm.compactor import budget_for, compact_transcript
from worlds.search.llm.tools import OPENAI_GRAPH_TOOLS, ToolContext
from worlds.search.reasoning.reasoner_agent import _recover_tool_calls_from_text
from worlds.search.reasoning.stage_prompts import DONE_GRADING_TOOL
from worlds.search.reasoning.repair import (
    RepairFinding,
    RepairPolicy,
    render_repair_message,
)

log = logging.getLogger(__name__)


_EXAMINER_SYSTEM_PROMPT = """\
You are the runtime examiner for the tour-based reasoning engine. The
drone has arrived at a tour stop. Given the candidate under inspection,
the operator's required + expected predicates, the per-frame SAM
attribute votes accumulated so far, and the memory of verdicts from
prior stops on the same tour, decide whether the candidate is the
operator's target.

Tools available (the same surface the Reasoners use):

  - ``search_features``: find features by query / category / spatial
    filter, optionally constrained by ``anchor_feature_id`` /
    ``relation`` / ``direction``. Use to verify operator claims like
    "near X" / "south of Y" against the graph.
  - ``get_feature_context``: one feature's metadata, centroid,
    extent, orientation, and canonical relations. Use to check the
    candidate's category, geometry, and named adjacencies. Runtime
    SAM detections are part of this one surface — reach them via
    ``search_features`` with ``provenance_filter=runtime`` /
    ``prior_confirmed`` when predicates name observed objects
    ("south of the cars", "between two buildings").
  - ``done_grading``: TERMINAL. Emit when you have enough evidence
    to commit. Most stops finish in 1-3 tool turns because the
    per-episode cache replays previous queries byte-identical.

Cross-stop memory rules (read the "MEMORY" block carefully):

  - When the memory confirms a predicate against this same fid, you
    can re-credit it without re-querying. Mention the memory hit in
    your reasoning so the chain of evidence stays traceable.
  - When the memory shows the predicate was refuted at another
    candidate, that does NOT carry over — predicates are per-
    candidate, not per-episode.
  - When the memory shows a related fact ("brown-roofed neighbour at
    stop N-2 confirmed"), use it to support an adjacency claim on
    the current candidate without re-issuing the same query.

After ``done_grading`` fires, commit one structured verdict:

  - ``predicates_passed``: predicates the runtime evidence (SAM
    attributes, graph queries, memory) positively confirms.
  - ``predicates_failed``: predicates the evidence directly
    contradicts.
  - ``predicates_unknown``: predicates with no supporting or
    contradicting evidence yet (the drone may have to dwell more
    frames before they resolve).
  - ``confidence`` in ``[0, 1]``: target-yes confidence. ``0.5`` is
    "unsure"; ``0.9`` is "commit to landing". Interpolate, do not
    snap.
  - ``satisfying_fid``: when the operator asked for a discrete object
    (a vehicle, a person, a piece of equipment) and a runtime row in
    evidence IS that object, its fid; the map feature it sits on is
    its location, not the object. ``null`` for a place or structure,
    or when nothing in evidence is the object.

Be calibrated. Every required predicate must be in ``predicates_passed``
before the executor will lock; missing required predicates pull
confidence down.
"""


_VL_EXAMINER_SYSTEM_PROMPT = """\
You are the runtime examiner for the tour-based reasoning engine. The
drone has arrived at a tour stop. You see one or more marked views of
the candidate's ground: a nadir crop in which every segmented object
on or beside the candidate is outlined and carries a numbered badge.
The CROPS legend under the text maps each numeral to that object's
fid, label, colour votes and position; numeral 1 is the candidate's
own mask when it has one. Use the pixels under the marks together
with the operator's predicates, the per-frame SAM attribute votes,
the cross-stop memory, and the graph tools to commit a verdict.
Reason over the pixels for the questions that need sub-region
evidence:

  - joint-attribute predicates (one mask that is simultaneously two
    colours / two materials / a structure plus a sub-part)
  - partial-object predicates (a fragment of the named object visible
    in the crop, e.g. just the front of a car)
  - spatial relations between objects visible IN THE SAME CROP (one
    mask next to / in front of / between others)

Consult the graph tools for predicates that name absolute geometry,
graph-named adjacency, or things the crop cannot show:

  - ``search_features``: find features by query / category / spatial
    filter, optionally with ``anchor_feature_id`` / ``relation`` /
    ``direction``. Use to verify "near X" / "south of Y" against the
    graph.
  - ``get_feature_context``: one feature's metadata, centroid, extent,
    orientation, canonical relations. Use to check the candidate's
    category, geometry, named adjacencies. Runtime SAM detections are
    part of this one surface — reach them via ``search_features`` with
    ``provenance_filter=runtime`` / ``prior_confirmed`` when predicates
    name observed objects ("south of the cars", "between two
    buildings") that may not be in the crop frame.
  - ``done_grading``: TERMINAL. Emit when you have enough evidence to
    commit.

Cross-stop memory rules (read the "MEMORY" block carefully):

  - When the memory confirms a predicate against this same fid, you
    can re-credit it without re-querying. Mention the memory hit in
    your reasoning.
  - When the memory shows the predicate was refuted at another
    candidate, that does NOT carry over.
  - When the memory shows a related fact ("brown-roofed neighbour at
    stop N-2 confirmed"), use it to support an adjacency claim
    without re-issuing the same query.

After ``done_grading`` fires, commit one structured verdict:

  - ``predicates_passed``: predicates the evidence (pixels, SAM
    attributes, graph queries, memory) positively confirms.
  - ``predicates_failed``: predicates the evidence directly
    contradicts.
  - ``predicates_unknown``: predicates with no supporting or
    contradicting evidence yet.
  - ``confidence`` in ``[0, 1]``: target-yes confidence. ``0.5`` is
    "unsure"; ``0.9`` is "commit to landing".
  - ``satisfying_fid``: when the operator asked for a discrete object
    (a vehicle, a person, a piece of equipment) and one marked object
    IS it, that mark's fid from the legend; the lot or road it sits on
    is its location, not the object. ``null`` for a place or
    structure, or when no mark is the object.

Be calibrated. Every required predicate must be in
``predicates_passed`` before the executor will lock; missing required
predicates pull confidence down. Pixels are evidence the same way the
SAM votes are: they support or contradict predicates. They do not
replace the graph tools when the predicate names absolute geometry.
"""


_EXAMINER_VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "reasoning",
        "predicates_passed",
        "predicates_failed",
        "predicates_unknown",
        "confidence",
        "satisfying_fid",
    ],
    "properties": {
        "reasoning": {
            "type": "string",
            "description": (
                "Justification for the verdict. Name the evidence you "
                "weighted (SAM attribute votes, graph query results, "
                "memory entries) and the confidence number you chose. "
                "Use as much length as the reasoning genuinely needs; "
                "the schema imposes no upper bound."
            ),
        },
        "predicates_passed": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Predicates the runtime evidence positively confirms. "
                "Required predicates not listed here will prevent the "
                "executor from locking."
            ),
        },
        "predicates_failed": {
            "type": "array",
            "items": {"type": "string"},
            "description": ("Predicates the runtime evidence directly contradicts."),
        },
        "predicates_unknown": {
            "type": "array",
            "items": {"type": "string"},
            "description": ("Predicates with no supporting or contradicting evidence."),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Target-yes confidence in [0, 1]. 0.5 = unsure; 0.9 = "
                "commit-to-landing certain. Interpolate; do not snap."
            ),
        },
        "satisfying_fid": {
            "type": ["string", "null"],
            "description": (
                "The fid of the one object in evidence that IS what the "
                "operator asked for, when that is a discrete object (a "
                "vehicle, a person, a piece of equipment): a marked "
                "detection's fid from the legend, or a runtime row from "
                "search_features. null when the operator's target is a "
                "place or structure, or when no object in evidence is it."
            ),
        },
    },
}


# Cap on tool turns before the examiner is forced to commit (defensive
# fence against pathological loops). Per-episode cache means typical
# stops finish in 1-3 turns; 16 leaves plenty of headroom.
MAX_EXAMINER_TOOL_TURNS: int = 16
MAX_EXAMINER_EMPTY_RESPONSES: int = 3


# Examiner protocol-miss policies. Used by both ``score_one_candidate``
# (text path) and ``score_one_candidate_vlm`` (vision path); the ``site``
# differentiates the two.
_EXAMINER_EMPTY_POLICY = RepairPolicy(
    site="examiner_empty",
    max_attempts=1,
    template="empty-turn",
)
_EXAMINER_INVALID_TOOL_POLICY = RepairPolicy(
    site="examiner_invalid_tool",
    max_attempts=1,
    template="protocol-shape",
)
_EXAMINER_VLM_EMPTY_POLICY = RepairPolicy(
    site="examiner_vlm_empty",
    max_attempts=1,
    template="empty-turn",
)
_EXAMINER_VLM_INVALID_TOOL_POLICY = RepairPolicy(
    site="examiner_vlm_invalid_tool",
    max_attempts=1,
    template="protocol-shape",
)


@dataclass
class ExaminerAgent:
    """The Examiner's LLM call: a fresh message history per candidate,
    driven through two step modes the scoring loop owns.

      - ``step_tools(tools)``: one tool-using turn against the graph tool
        surface plus the terminal ``done_grading``; the loop dispatches
        the results and calls ``step_tools`` again until ``done_grading``
        fires.
      - ``step_structured(schema)``: one structured reply against the
        verdict schema, after the tool loop ends.

    ``transport_kind="examiner"`` is set on every request so the flight
    log attributes Examiner calls apart from the Reasoner's.
    """

    vllm_url: str
    model: str
    system_prompt: str
    api_key: str = "EMPTY"
    timeout: float = field(default_factory=reasoner_timeout_s)
    seed: int | None = None
    reasoner_index: int | None = None
    messages: list[dict] = field(default_factory=list)
    #: Setting it aborts the call out and refuses the next.
    cancel_event: threading.Event | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def _watch(self, kwargs: dict[str, Any], site: str) -> None:
        """Hand the call the cancel event, or refuse it when already set."""
        if self.cancel_event is None:
            return
        if self.cancel_event.is_set():
            raise CallCancelled(f"{site}: cancel_event set before dispatch")
        kwargs["cancel_event"] = self.cancel_event

    # ------------------------------------------------------------------
    # Message-history helpers
    # ------------------------------------------------------------------

    def append_user(self, content: str) -> None:
        """Append the candidate's bundle (or any user-role turn)."""
        self.messages.append({"role": "user", "content": content})

    def append_repair(self, message: str) -> None:
        """Same shape as Reasoner.append_repair: signal a protocol miss."""
        body = f"[Repair] {message.strip()}"
        self.append_user(body)

    # ------------------------------------------------------------------
    # Step modes
    # ------------------------------------------------------------------

    def step_structured(
        self, schema: dict, *, schema_name: str = "examiner_verdict"
    ) -> dict:
        """One-shot structured-output reply against ``schema``.

        Mirrors ``Reasoner.step_structured`` byte-for-byte; only the
        ``transport_kind`` tag differs so the flight log can attribute
        Examiner calls.
        """
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "model": self.model,
            "messages": self.messages,
            **thinking_sampling_kwargs(temperature=1.0),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema,
                    "strict": True,
                },
            },
            "transport_kind": "examiner",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        self._watch(kwargs, "examiner.step_structured")
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("examiner"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            site="examiner.step_structured",
            transport_subagent_id=sub_id,
            cancel_event=self.cancel_event,
        )

        resp = _chat_completions_raw(
            self.vllm_url, self.api_key, **kwargs
        )
        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text.strip():
            raise ValueError(
                f"examiner structured step returned empty content "
                f"(finish_reason={choice.finish_reason})"
            )
        try:
            parsed = parse_structured_json(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"examiner structured step produced non-JSON: {e}; text={text[:500]!r}"
            ) from e
        reasoning_text = (
            (choice.message.reasoning or "") if choice.message.reasoning else ""
        )
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "reasoning_content": reasoning_text,
            }
        )
        return parsed

    def step_tools(
        self,
        tools: list[dict],
        *,
        tool_choice: str | dict = "auto",
    ) -> dict:
        """One tool-using turn. Same return shape as ``Reasoner.step_tools``.

        Returned shape:
            {"kind": "tool_call", "tool_calls": [...], "raw_message": {...}}
            {"kind": "text", "content": "<assistant text>"}
        """
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "model": self.model,
            "messages": self.messages,
            **thinking_sampling_kwargs(temperature=1.0),
            "tools": tools,
            "tool_choice": tool_choice,
            "transport_kind": "examiner",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        self._watch(kwargs, "examiner.step_tools")
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("examiner"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            tools=tools,
            site="examiner.step_tools",
            transport_subagent_id=sub_id,
            cancel_event=self.cancel_event,
        )

        resp = _chat_completions_raw(
            self.vllm_url, self.api_key, **kwargs
        )
        choice = resp.choices[0]
        msg = choice.message
        reasoning_text = msg.reasoning or ""
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "reasoning_content": reasoning_text,
        }
        registered = {
            (t.get("function") or {}).get("name", "")
            for t in tools
            if (t.get("function") or {}).get("name")
        }
        if msg.tool_calls:
            server_calls = [
                {
                    "id": tc.id,
                    "type": tc.type or "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            if all(tc["function"]["name"] in registered for tc in server_calls):
                assistant_msg["content"] = msg.content or ""
                assistant_msg["tool_calls"] = server_calls
                self.messages.append(assistant_msg)
                return {
                    "kind": "tool_call",
                    "tool_calls": server_calls,
                    "raw_message": assistant_msg,
                }
            log.info(
                "examiner server returned %d tool_call(s) with unregistered "
                "names, dropping and re-parsing transcript (names=%s)",
                len(server_calls),
                [tc["function"]["name"][:80] for tc in server_calls],
            )
        text = msg.content or ""
        recovered = _recover_tool_calls_from_text(
            reasoning_text, tools, registered
        ) + _recover_tool_calls_from_text(text, tools, registered)
        if recovered:
            assistant_msg["content"] = text
            assistant_msg["tool_calls"] = recovered
            self.messages.append(assistant_msg)
            log.info(
                "examiner recovered %d tool_call(s) from reasoning (names=%s)",
                len(recovered),
                [tc["function"]["name"] for tc in recovered],
            )
            return {
                "kind": "tool_call",
                "tool_calls": recovered,
                "raw_message": assistant_msg,
                "recovered_from_reasoning": True,
            }
        assistant_msg["content"] = text
        self.messages.append(assistant_msg)
        return {"kind": "text", "content": text}

    def append_tool_result(self, tool_call_id: str, name: str, result: Any) -> None:
        """Append a tool-result message after dispatching a tool call.

        Same contract as ``Reasoner.append_tool_result`` so
        ``_dispatch_reasoner_tool_calls`` works against either agent.
        """
        if isinstance(result, str):
            content = result
        else:
            try:
                content = json.dumps(result, default=str)
            except (TypeError, ValueError):
                content = str(result)
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": name,
                "content": content,
            }
        )


def _commit_examiner_repair(
    *,
    agent: ExaminerAgent,
    policy: RepairPolicy,
    findings: list[RepairFinding],
) -> None:
    """Examiner sites share one shape across text + vlm paths."""
    agent.append_repair(render_repair_message(policy=policy, findings=findings))


# ---------------------------------------------------------------------------
# Cross-stop memory
# ---------------------------------------------------------------------------


@dataclass
class _CandidateEvidence:
    """Per-candidate evidence accumulated across stops on the same tour."""

    fid: str
    confirmed_predicates: list[str] = field(default_factory=list)
    refuted_predicates: list[str] = field(default_factory=list)
    unknown_predicates: list[str] = field(default_factory=list)
    last_confidence: float = 0.0


@dataclass
class ExaminerMemory:
    """Per-episode examiner memory carried across tour stops.

    The memory grows as stops complete; the examiner reads a summary
    view at the start of each call and writes its verdict back at the
    end. The end-of-tour judge reads :attr:`by_fid` directly to
    enumerate every candidate the examiner has scored and the
    predicates each has cleared / failed / left unknown.
    """

    by_fid: dict[str, _CandidateEvidence] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update_from_verdict(
        self,
        verdict: "ExaminerVerdict",
        *,
        required_predicates: list[str],
        step_idx: int,
    ) -> None:
        """Fold a verdict into the cross-stop cache.

        Accumulates predicate confirmations / refutations / unknowns
        per candidate so the next stop's examiner prompt + the
        end-of-tour judge both see the running history. No commit
        side-effect fires here; the judge is the only commit path.
        """
        del required_predicates, step_idx
        with self._lock:
            ev = self.by_fid.setdefault(
                verdict.candidate_fid, _CandidateEvidence(fid=verdict.candidate_fid)
            )
            # Refuted-this-call removes from confirmed so a later
            # contradiction wins.
            passed_set = set(ev.confirmed_predicates) | set(verdict.predicates_passed)
            failed_set = set(ev.refuted_predicates) | set(verdict.predicates_failed)
            passed_set -= failed_set
            unknown_set = (
                (set(ev.unknown_predicates) | set(verdict.predicates_unknown))
                - passed_set
                - failed_set
            )
            ev.confirmed_predicates = sorted(passed_set)
            ev.refuted_predicates = sorted(failed_set)
            ev.unknown_predicates = sorted(unknown_set)
            ev.last_confidence = float(verdict.confidence)

    def cache_view(self, candidate_fid: str | None = None) -> str:
        """Render a compact memory snapshot for the examiner's prompt.

        When ``candidate_fid`` is provided, this candidate's evidence
        leads the block. Other candidates' evidence trails, ordered by
        most-recent confidence.
        """
        with self._lock:
            if not self.by_fid:
                return "  (no prior stops on this tour)"
            ordered = sorted(
                self.by_fid.values(),
                key=lambda ev: (
                    0 if ev.fid == candidate_fid else 1,
                    -ev.last_confidence,
                ),
            )
            lines: list[str] = []
            for ev in ordered:
                tag = " (current)" if ev.fid == candidate_fid else ""
                lines.append(
                    f"  - {ev.fid}{tag}: passed={ev.confirmed_predicates}, "
                    f"failed={ev.refuted_predicates}, "
                    f"unknown={ev.unknown_predicates}, "
                    f"last_confidence={ev.last_confidence:.2f}"
                )
            return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bundle + verdict
# ---------------------------------------------------------------------------


@dataclass
class ExaminerBundle:
    """Per-stop examiner input.

    Shared-prefix blocks (operator intel, parser decomposition, memory
    cache view) sit at the top of the rendered user message; per-call
    tail (candidate fid, ROI, attribute votes, predicates) at the
    bottom for APC cache stability.
    """

    operator_intel: str
    parser_decomposition: str
    candidate_fid: str
    candidate_anchor_summary: str = ""
    candidate_attributes_so_far: dict[str, dict[str, int]] = field(default_factory=dict)
    required_predicates: list[str] = field(default_factory=list)
    expected_predicates: list[str] = field(default_factory=list)
    cache_view: str = ""
    frame_idx: int = 0
    stop_id: str = ""
    # Optional pixel-grounded crops the VL examiner reads. List of
    # ``(label, jpeg_bytes)`` pairs in the order they should appear in
    # the user message. ``label`` is rendered into the text prefix so
    # the model can reference each crop ("crop 1: candidate=detected_4
    # observation=front facade"). Text-mode examiner ignores this field.
    crops: list[tuple[str, bytes]] = field(default_factory=list)


@dataclass
class ExaminerVerdict:
    """Examiner output for one stop arrival."""

    candidate_fid: str
    predicates_passed: list[str] = field(default_factory=list)
    predicates_failed: list[str] = field(default_factory=list)
    predicates_unknown: list[str] = field(default_factory=list)
    confidence: float = 0.0
    satisfying_fid: str | None = None
    reasoning: str = ""
    raw: dict = field(default_factory=dict)
    n_tool_turns: int = 0
    tool_cache: dict = field(default_factory=dict)


def _render_attribute_votes(votes: dict[str, dict[str, int]]) -> str:
    if not votes:
        return "  (no attribute votes yet)"
    lines: list[str] = []
    for attr, values in sorted(votes.items()):
        if not isinstance(values, dict):
            continue
        ordered = sorted(values.items(), key=lambda kv: (-int(kv[1]), kv[0]))
        rendered = ", ".join(f"{v}={c}" for v, c in ordered[:6])
        lines.append(f"  - {attr}: {rendered}")
    return "\n".join(lines) if lines else "  (no attribute votes yet)"


def _render_bundle_user_message(bundle: ExaminerBundle) -> str:
    """Compose the prefix-stable user message.

    Shared blocks first (cache-friendly), then candidate tail.
    """
    head_blocks: list[str] = []
    head_blocks.append(f"OPERATOR INTEL:\n{bundle.operator_intel or '(none)'}".rstrip())
    head_blocks.append(
        f"PARSER DECOMPOSITION:\n{bundle.parser_decomposition or '(none)'}".rstrip()
    )
    head_blocks.append(
        f"MEMORY (verdicts from prior stops on this tour):\n{bundle.cache_view or '  (no prior stops)'}"
    )

    tail_blocks: list[str] = []
    tail_blocks.append(f"=== STOP {bundle.stop_id or '?'} frame {bundle.frame_idx} ===")
    tail_blocks.append(f"CANDIDATE: {bundle.candidate_fid}")
    if bundle.candidate_anchor_summary:
        tail_blocks.append(
            f"ANCHOR CONTEXT:\n{bundle.candidate_anchor_summary}".rstrip()
        )
    tail_blocks.append(
        "ATTRIBUTE VOTES (per-frame SAM):\n"
        + _render_attribute_votes(bundle.candidate_attributes_so_far)
    )
    if bundle.required_predicates:
        tail_blocks.append(
            "REQUIRED PREDICATES (must hold for lock):\n  - "
            + "\n  - ".join(bundle.required_predicates)
        )
    if bundle.expected_predicates:
        tail_blocks.append(
            "EXPECTED PREDICATES (informational):\n  - "
            + "\n  - ".join(bundle.expected_predicates)
        )

    return "\n\n".join(head_blocks + tail_blocks)


# ---------------------------------------------------------------------------
# Verdict commit packet
# ---------------------------------------------------------------------------


def _build_verdict_commit_packet(
    *, candidate_fid: str, required_predicates: list[str]
) -> str:
    """Render the verdict-commit user message handed to the agent after
    ``done_grading`` fires.

    The agent reasons inside ``<think>...</think>`` over the tool-loop
    evidence and commits a ``_EXAMINER_VERDICT_SCHEMA``-shaped JSON
    object after ``</think>``. xgrammar enforces the schema on the
    post-``</think>`` span.
    """
    if required_predicates:
        req_block = "\n".join(f"  - {p}" for p in required_predicates)
    else:
        req_block = "  (none)"
    return (
        "You have finished querying. Reason inside "
        "``<think>...</think>`` (concise drafts, ~5 words per step) "
        "over the tool-loop evidence, then after ``</think>`` emit "
        "ONE JSON object matching the verdict schema.\n\n"
        f"Candidate fid being judged: {candidate_fid}\n\n"
        "Required predicates (each MUST appear in "
        "``predicates_passed`` for the executor to lock):\n"
        f"{req_block}\n\n"
        "The schema requires ``reasoning`` (justification quoting "
        "the evidence), ``predicates_passed``, ``predicates_failed``, "
        "``predicates_unknown``, and ``confidence`` in [0, 1]. 0.5 = "
        "unsure; 0.9 = commit-to-landing certain. Interpolate; do "
        "not snap. Missing required predicates pull confidence "
        "down."
    )


def _clamp_confidence(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _defensive_verdict(
    bundle: ExaminerBundle, reason: str, *, n_tool_turns: int = 0
) -> ExaminerVerdict:
    """Verdict when the LLM loop fails. All predicates unknown; zero confidence."""
    return ExaminerVerdict(
        candidate_fid=bundle.candidate_fid,
        predicates_passed=[],
        predicates_failed=[],
        predicates_unknown=list(bundle.required_predicates)
        + list(bundle.expected_predicates),
        confidence=0.0,
        reasoning=f"(defensive fallback: {reason})",
        raw={"fallback": reason},
        n_tool_turns=n_tool_turns,
    )


# ---------------------------------------------------------------------------
# Top-level examiner call
# ---------------------------------------------------------------------------

def _refused(exc: httpx.HTTPStatusError) -> bool:
    """The serve refused the request the Examiner built (an oversize prompt,
    a malformed body): the call's own failure, answered by a fallback
    verdict. Any other status error (a 5xx, or the serve's weather in
    ``TRANSIENT_CLIENT_STATUSES``) is the serve being down and raises."""
    status = exc.response.status_code
    return status < 500 and status not in TRANSIENT_CLIENT_STATUSES


def score_one_candidate(
    *,
    bundle: ExaminerBundle,
    ctx: ToolContext,
    model: str,
    vllm_url: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
    seed: int | None = None,
    cancel_event: threading.Event | None = None,
) -> ExaminerVerdict:
    """Run a tool-using examiner call against the candidate.

    Runs on :class:`ExaminerAgent`. Tool surface: ``search_features``,
    ``get_feature_context`` over the one provenance-tagged world-state
    graph. Terminal: ``done_grading``. After the tool loop the agent
    commits one
    thinking + structured-output call against
    :data:`_EXAMINER_VERDICT_SCHEMA`: the model reasons inside
    ``<think>...</think>`` over the tool-loop evidence and emits the
    schema-conformant JSON after ``</think>``.

    Returns :class:`ExaminerVerdict`. A verdict the model leaves
    unparseable, or a request the serve refuses (a 4xx other than a
    timeout or rate limit), is the defensive "all unknown, confidence
    0.0" fallback, which the Judge reads as no evidence either way; a
    cancelled call is the same fallback, discarded by the closed round. A
    transport failure that outlasts the client's retries raises: the
    serve is down and the episode is infrastructure's, not the method's.
    """
    if cancel_event is not None and cancel_event.is_set():
        return _defensive_verdict(bundle, "cancelled before send")

    examiner_ctx = dataclasses.replace(ctx, tool_cache_counters={"hits": 0, "misses": 0})

    agent = ExaminerAgent(
        vllm_url=vllm_url,
        model=model,
        system_prompt=_EXAMINER_SYSTEM_PROMPT,
        api_key=api_key,
        timeout=timeout,
        seed=seed,
        reasoner_index=None,
        cancel_event=cancel_event,
    )

    agent.append_user(_render_bundle_user_message(bundle))

    from worlds.search.reasoning.reasoner_loop import _dispatch_tool_calls

    examiner_tools = OPENAI_GRAPH_TOOLS + [DONE_GRADING_TOOL]
    done_signal: list[bool] = [False]

    def _capture_done(args: dict) -> dict:
        del args
        done_signal[0] = True
        return {"acknowledged": True}

    extra_dispatch = {"done_grading": _capture_done}
    terminal_names = frozenset({"done_grading"})

    n_tool_turns = 0
    empty_response_count = 0
    tag = f"examiner.{bundle.candidate_fid}"

    parsed: dict | None = None
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return _defensive_verdict(
                    bundle, "cancelled mid-loop", n_tool_turns=n_tool_turns
                )
            if n_tool_turns >= MAX_EXAMINER_TOOL_TURNS:
                log.warning(
                    "%s tool-turn cap (%d) reached before done_grading; "
                    "committing partial verdict",
                    tag,
                    MAX_EXAMINER_TOOL_TURNS,
                )
                break
            try:
                with net_meter_stage("examiner_tools"):
                    result = agent.step_tools(examiner_tools, tool_choice="auto")
            except httpx.HTTPStatusError as exc:
                if not _refused(exc):
                    raise
                log.warning(
                    "%s step_tools refused (%d); committing partial verdict",
                    tag,
                    exc.response.status_code,
                )
                break

            if result["kind"] == "tool_call":
                _dispatch_tool_calls(
                    agent,
                    result["tool_calls"],
                    examiner_ctx,
                    extra_dispatch=extra_dispatch,
                    history=None,
                    dispatch_history=None,
                    terminal_tool_names=terminal_names,
                )
                n_tool_turns += 1
                empty_response_count = 0
                if done_signal[0]:
                    log.info("%s done_grading after %d tool turns", tag, n_tool_turns)
                    break
                continue

            text = (result.get("content") or "").strip()
            if not text:
                empty_response_count += 1
                cap_reached = empty_response_count >= MAX_EXAMINER_EMPTY_RESPONSES
                empty_findings = [
                    RepairFinding(
                        kind="empty_turn",
                        context={
                            "suggested_next_action": (
                                "emit a real tool call (search_features / "
                                "get_feature_context) or "
                                "``done_grading`` if you have enough "
                                "evidence to commit the verdict"
                            ),
                        },
                    )
                ]
                _commit_examiner_repair(
                    agent=agent,
                    policy=_EXAMINER_EMPTY_POLICY,
                    findings=empty_findings,
                )
                if cap_reached:
                    break
                continue

            invalid_findings = [
                RepairFinding(
                    kind="invalid_tool_name",
                    explanation=(
                        "Examiner expects a tool call. Emit a "
                        "world-state query or ``done_grading`` when you "
                        "have enough evidence."
                    ),
                )
            ]
            _commit_examiner_repair(
                agent=agent,
                policy=_EXAMINER_INVALID_TOOL_POLICY,
                findings=invalid_findings,
            )

        # Verdict commit: one thinking + structured-output call against
        # the agent's persistent history. xgrammar engages on the
        # post-``</think>`` JSON span.
        try:
            agent.append_user(
                _build_verdict_commit_packet(
                    candidate_fid=bundle.candidate_fid,
                    required_predicates=list(bundle.required_predicates),
                )
            )
            with net_meter_stage("examiner_verdict"):
                parsed = agent.step_structured(
                    _EXAMINER_VERDICT_SCHEMA,
                    schema_name="examiner_verdict",
                )
        except ValueError as exc:
            log.warning("%s verdict unparseable (%s); emitting fallback verdict", tag, exc)
        except httpx.HTTPStatusError as exc:
            if not _refused(exc):
                raise
            log.warning(
                "%s verdict commit refused (%d); emitting fallback verdict",
                tag,
                exc.response.status_code,
            )
    except CallCancelled:
        return _defensive_verdict(bundle, "cancelled in flight", n_tool_turns=n_tool_turns)

    tool_cache = dict(examiner_ctx.tool_cache_counters or {})
    if not isinstance(parsed, dict):
        verdict = _defensive_verdict(
            bundle, "verdict missing or unparseable", n_tool_turns=n_tool_turns
        )
        verdict.tool_cache = tool_cache
        return verdict

    return ExaminerVerdict(
        candidate_fid=bundle.candidate_fid,
        predicates_passed=[str(p) for p in parsed.get("predicates_passed") or []],
        predicates_failed=[str(p) for p in parsed.get("predicates_failed") or []],
        predicates_unknown=[str(p) for p in parsed.get("predicates_unknown") or []],
        confidence=_clamp_confidence(parsed.get("confidence")),
        satisfying_fid=_clean_fid(parsed.get("satisfying_fid")),
        reasoning=str(parsed.get("reasoning") or ""),
        raw=parsed,
        n_tool_turns=n_tool_turns,
        tool_cache=tool_cache,
    )


def _clean_fid(value: object) -> str | None:
    """A named fid, or ``None`` for empty and the spelled-out nulls."""
    text = str(value or "").strip()
    return text if text and text.lower() not in {"null", "none", "n/a"} else None


def _render_vl_crop_prefix(crops: list[tuple[str, bytes]]) -> str:
    """Build the text prefix that labels each VL crop in order.

    The labels let the model reference crops by ordinal in its reasoning
    ("crop 1 shows the gray roof but crop 2 does not"). Order matches
    the image content parts appended after the text block.
    """

    if not crops:
        return ""
    lines = ["CROPS (one image per labelled entry, in order):"]
    for i, (label, _jpeg) in enumerate(crops, start=1):
        lines.append(f"  - crop {i}: {label}")
    return "\n".join(lines)


def score_one_candidate_vlm(
    *,
    bundle: ExaminerBundle,
    ctx: ToolContext,
    model: str,
    vllm_url: str,
    api_key: str = "EMPTY",
    timeout: float = 180.0,
    seed: int | None = None,
    cancel_event: threading.Event | None = None,
) -> ExaminerVerdict:
    """VL-augmented examiner call.

    Same contract as :func:`score_one_candidate` (returns a
    :class:`ExaminerVerdict`). The first user message is multi-part:
    the existing prefix-stable text block (operator intel, parser
    decomposition, memory cache view, attribute votes, predicates)
    plus one JPEG content part per entry in ``bundle.crops``.

    Tool-result turns are text-only; images do not re-ride through
    every iteration, which keeps APC prefix stability and KV growth
    bounded after turn 1.

    When ``bundle.crops`` is empty (no runtime detections backing the
    observation, or all crops dropped at the staleness / mask-size
    gate), falls back to :func:`score_one_candidate` so the caller does
    not have to branch on emptiness.
    """

    if not bundle.crops:
        return score_one_candidate(
            bundle=bundle,
            ctx=ctx,
            model=model,
            vllm_url=vllm_url,
            api_key=api_key,
            timeout=timeout,
            seed=seed,
            cancel_event=cancel_event,
        )

    if cancel_event is not None and cancel_event.is_set():
        return _defensive_verdict(bundle, "cancelled before send")

    examiner_ctx = dataclasses.replace(ctx, tool_cache_counters={"hits": 0, "misses": 0})

    agent = ExaminerAgent(
        vllm_url=vllm_url,
        model=model,
        system_prompt=_VL_EXAMINER_SYSTEM_PROMPT,
        api_key=api_key,
        timeout=timeout,
        seed=seed,
        reasoner_index=None,
        cancel_event=cancel_event,
    )

    text_body = (
        _render_bundle_user_message(bundle)
        + "\n\n"
        + _render_vl_crop_prefix(bundle.crops)
    )
    from worlds.llm.vlm import build_vision_user_content

    vision_content = build_vision_user_content(
        text_body, [jpeg for _label, jpeg in bundle.crops]
    )
    agent.messages.append({"role": "user", "content": vision_content})

    from worlds.search.reasoning.reasoner_loop import _dispatch_tool_calls

    examiner_tools = OPENAI_GRAPH_TOOLS + [DONE_GRADING_TOOL]
    done_signal: list[bool] = [False]

    def _capture_done(args: dict) -> dict:
        del args
        done_signal[0] = True
        return {"acknowledged": True}

    extra_dispatch = {"done_grading": _capture_done}
    terminal_names = frozenset({"done_grading"})

    n_tool_turns = 0
    empty_response_count = 0
    tag = f"examiner_vl.{bundle.candidate_fid}"

    parsed: dict | None = None
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return _defensive_verdict(
                    bundle, "cancelled mid-loop", n_tool_turns=n_tool_turns
                )
            if n_tool_turns >= MAX_EXAMINER_TOOL_TURNS:
                log.warning(
                    "%s tool-turn cap (%d) reached before done_grading; "
                    "committing partial verdict",
                    tag,
                    MAX_EXAMINER_TOOL_TURNS,
                )
                break
            try:
                with net_meter_stage("examiner_vl_tools"):
                    result = agent.step_tools(examiner_tools, tool_choice="auto")
            except httpx.HTTPStatusError as exc:
                if not _refused(exc):
                    raise
                log.warning(
                    "%s step_tools refused (%d); committing partial verdict",
                    tag,
                    exc.response.status_code,
                )
                break

            if result["kind"] == "tool_call":
                _dispatch_tool_calls(
                    agent,
                    result["tool_calls"],
                    examiner_ctx,
                    extra_dispatch=extra_dispatch,
                    history=None,
                    dispatch_history=None,
                    terminal_tool_names=terminal_names,
                )
                n_tool_turns += 1
                empty_response_count = 0
                if done_signal[0]:
                    log.info("%s done_grading after %d tool turns", tag, n_tool_turns)
                    break
                continue

            text = (result.get("content") or "").strip()
            if not text:
                empty_response_count += 1
                cap_reached = empty_response_count >= MAX_EXAMINER_EMPTY_RESPONSES
                empty_findings = [
                    RepairFinding(
                        kind="empty_turn",
                        context={
                            "suggested_next_action": (
                                "emit a real tool call (search_features / "
                                "get_feature_context) or "
                                "``done_grading`` if you have enough "
                                "evidence to commit the verdict"
                            ),
                        },
                    )
                ]
                _commit_examiner_repair(
                    agent=agent,
                    policy=_EXAMINER_VLM_EMPTY_POLICY,
                    findings=empty_findings,
                )
                if cap_reached:
                    break
                continue

            invalid_findings = [
                RepairFinding(
                    kind="invalid_tool_name",
                    explanation=(
                        "Examiner expects a tool call. Emit a "
                        "world-state query or ``done_grading`` when you "
                        "have enough evidence."
                    ),
                )
            ]
            _commit_examiner_repair(
                agent=agent,
                policy=_EXAMINER_VLM_INVALID_TOOL_POLICY,
                findings=invalid_findings,
            )

        try:
            agent.append_user(
                _build_verdict_commit_packet(
                    candidate_fid=bundle.candidate_fid,
                    required_predicates=list(bundle.required_predicates),
                )
            )
            with net_meter_stage("examiner_vl_verdict"):
                parsed = agent.step_structured(
                    _EXAMINER_VERDICT_SCHEMA,
                    schema_name="examiner_verdict",
                )
        except ValueError as exc:
            log.warning("%s verdict unparseable (%s); emitting fallback verdict", tag, exc)
        except httpx.HTTPStatusError as exc:
            if not _refused(exc):
                raise
            log.warning(
                "%s verdict commit refused (%d); emitting fallback verdict",
                tag,
                exc.response.status_code,
            )
    except CallCancelled:
        return _defensive_verdict(bundle, "cancelled in flight", n_tool_turns=n_tool_turns)

    tool_cache = dict(examiner_ctx.tool_cache_counters or {})
    if not isinstance(parsed, dict):
        verdict = _defensive_verdict(
            bundle, "verdict missing or unparseable", n_tool_turns=n_tool_turns
        )
        verdict.tool_cache = tool_cache
        return verdict

    return ExaminerVerdict(
        candidate_fid=bundle.candidate_fid,
        predicates_passed=[str(p) for p in parsed.get("predicates_passed") or []],
        predicates_failed=[str(p) for p in parsed.get("predicates_failed") or []],
        predicates_unknown=[str(p) for p in parsed.get("predicates_unknown") or []],
        confidence=_clamp_confidence(parsed.get("confidence")),
        satisfying_fid=_clean_fid(parsed.get("satisfying_fid")),
        reasoning=str(parsed.get("reasoning") or ""),
        raw=parsed,
        n_tool_turns=n_tool_turns,
        tool_cache=tool_cache,
    )


__all__ = [
    "MAX_EXAMINER_TOOL_TURNS",
    "ExaminerAgent",
    "ExaminerBundle",
    "ExaminerMemory",
    "ExaminerVerdict",
    "score_one_candidate",
    "score_one_candidate_vlm",
]
