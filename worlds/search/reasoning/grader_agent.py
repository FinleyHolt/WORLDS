"""Shared LLM tool-loop transport for structured world-state checks.

``GraderAgent`` is the reusable per-call LLM message-history + tool-loop
driver. It backs two callers: the Stage-6a plan-quality check (grounding
the operator's spatial predicates against the resolved target by querying
the same world-state tools the Reasoner used), and (reused as transport)
the multimodal Examiner's leaf scoring (``score_one_candidate_vlm`` in
``examiner_agent.py``, invoked from ``search_loop.py``). The class name is retained as a code identifier; the
paper concept a reader maps it to is the Examiner.

Mirrors ``reasoner_agent.Reasoner``: a persistent message history per
call (fresh-context), driven through two step modes the orchestrator
owns. The render spec is not re-checked for predicate re-encoding; under
the candidate-scorer architecture the spec is a thin pointer
(``features:ids=<resolved_id>`` plus ``anchor_reference`` decoration);
the check lives here.

Two step modes:

  - ``step_tools(tools)``: one tool-using turn against the
    graph + SAM tool surface plus a terminal ``done_grading``
    sentinel. The orchestrator dispatches results and calls
    ``step_tools`` again until ``done_grading`` fires.
  - ``step_structured(schema)``: one-shot structured-output reply
    against the verdict schema. Used to commit
    ``{reasoning, alpha, flaw_code, unverified_predicates}`` after
    the tool loop ends.

``transport_kind="grader"`` is set on every request body so the
dashboard / flight log can attribute grader calls separately from
reasoner / critic / scout calls.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from worlds.search.llm.compactor import budget_for, compact_transcript
from worlds.llm.http import CallCancelled, _chat_completions_raw, reasoner_timeout_s
from worlds.llm.structured_json import parse_structured_json
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.vendor.qwen3coder_tool_parser import (
    extract_tool_calls as _qwen3coder_extract_tool_calls,
    mint_tool_call_id as _qwen3coder_mint_tool_call_id,
)

log = logging.getLogger(__name__)


def _recover_tool_calls_from_text(
    text: str, tools: list[dict], registered_names: set[str]
) -> list[dict]:
    """Same vendored-qwen3_coder recovery as the reasoner uses.

    vLLM's reasoning parser captures everything before ``</think>`` into
    ``reasoning_content``; the server-side tool parser only sees
    post-``</think>``. When the model emits a ``<tool_call>...</tool_call>``
    envelope inside ``<think>`` the call surfaces as ``content=""``,
    ``tool_calls=[]``. Re-parse the full reasoning + content here with
    the same parser the server uses so the call still fires.
    """
    if not text:
        return []
    parsed = _qwen3coder_extract_tool_calls(text, tools)
    out: list[dict] = []
    for entry in parsed:
        name = entry.get("name")
        if not isinstance(name, str) or name not in registered_names:
            continue
        args = entry.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args or {})
        out.append(
            {
                "id": _qwen3coder_mint_tool_call_id(),
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    return out


_GRADER_SYSTEM_PROMPT = """\
You are the streaming grader. One reasoner's reasoner has resolved an
operator instruction to an ordered list of target candidate
feature_ids (best first) and committed a tour plan over them. Your job is to
verify the operator's spatial predicates against the resolved
candidates by querying the world-state graph, then commit an ordinal
``plan_quality`` over the five-level alphabet
``excellent``, ``good``, ``adequate``, ``poor``, ``broken``.

You have the same tool surface the reasoner used (search_features,
get_feature_context over the one provenance-tagged world-state graph)
and a terminal ``done_grading`` sentinel. The world is read-only from
here. Most of
your lookups will hit the per-episode tool-result cache that Stage 2
already warmed, so each query is cheap.

Verification scope.

  - Verifiable predicates: the named anchors the operator cited,
    geometric relations between anchors (corner-of, adjacent-to,
    between, across-from, cardinal-of), category constraints on
    the target itself, and distance / direction relations the
    prebake graph carries.
  - Non-verifiable-at-preflight predicates: predicates the prebake
    graph cannot settle, runtime-only evidence, and any predicate
    that requires per-frame perception. These belong to the runtime
    examiner and stop-round reasoners and are not the grader's job to
    settle here.

Open-questions contract.

  The Stage-2 receipt carries an ``open_questions`` array: predicates
  the reasoner flagged for the runtime to confirm in-flight. Read it.
  Predicates listed there are honest handoffs; do not penalise the
  plan for any predicate the reasoner put in open_questions. The
  grader's role on open-questions predicates is to confirm the
  handoff exists.

  If a predicate is non-verifiable at preflight AND missing from
  open_questions, the reasoner silently dropped it. Record those in
  ``unverified_predicates`` so the runtime briefer can seed them
  downstream.

Plan-quality rubric.

  ``excellent``   Every operator predicate the grader can verify at
                  preflight checks out against the resolved target's
                  centroid / bbox / edges. Any non-verifiable
                  predicate is present in open_questions.

  ``good``        Resolved target's category matches target_noun and
                  every verifiable predicate the grader actually
                  checked passed, with at most one minor caveat
                  surfaced in ``unverified_predicates``.

  ``adequate``    Target resolution looks right but two or more
                  preflight-verifiable predicates the grader could
                  have checked remain unverified (no tool query in
                  this run, no open_questions handoff). Plan is
                  plausible but unaudited.

  ``poor``        At least one verifiable predicate was checked and
                  the resolved feature contradicts it (target on the
                  wrong side of the anchor, distance wrong, named
                  anchor not adjacent, and so on). Resolution is
                  suspect.

  ``broken``      Resolved feature's category contradicts target_noun
                  (boat vs building, road vs car, wall vs building),
                  OR no target was resolved when the instruction had
                  grounding the resolver should have used. Maps to
                  flaw_code=wrong_features.

The render spec rendering shape — ``features:ids=<resolved_id>`` with
``anchor_reference`` decoration layers — is the expected output of
the candidate-scorer renderer. It is NOT an unfaithful spec; do not
penalise the plan for that rendering pattern.

Thinking-and-emit contract.

Inside <think> you may reason in any form — prose, sketches of tool
arguments, whatever helps you decide. Anything inside <think> is
scratch and does not execute. Only what you emit on the tool-call
channel after </think> actually fires. When you have decided, commit
by emitting the call after </think>; do not assume a draft inside
<think> will be picked up.

When reasoning inside <think>, keep each thinking step to a minimum
draft of about 5 words. Reach a decision quickly. Do not restate the
plan, do not enumerate alternatives you already rejected, do not
loop.

When every verifiable predicate has been checked (or you have
established that the predicate is non-verifiable and the reasoner's
open_questions handoff exists), call ``done_grading``. The
orchestrator then asks you for the structured verdict; commit it
with the reasoning naming the specific predicate(s) you verified and
the plan_quality ordinal you chose."""


@dataclass
class GraderAgent:
    """Persistent message history for one grader-stage LLM."""

    vllm_url: str
    model: str
    api_key: str = "EMPTY"
    timeout: float = field(default_factory=reasoner_timeout_s)
    seed: int | None = None
    reasoner_index: int | None = None
    messages: list[dict] = field(default_factory=list)
    #: Setting it aborts the call out and refuses the next.
    cancel_event: threading.Event | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages.append({"role": "system", "content": _GRADER_SYSTEM_PROMPT})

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
        """Append the grader stage prompt packet (or any user-role turn)."""
        self.messages.append({"role": "user", "content": content})

    def append_repair(self, message: str) -> None:
        """Same shape as Reasoner.append_repair: signal a protocol miss."""
        body = f"[Repair] {message.strip()}"
        self.append_user(body)

    # ------------------------------------------------------------------
    # Step modes
    # ------------------------------------------------------------------

    def step_structured(
        self, schema: dict, *, schema_name: str = "grader_verdict"
    ) -> dict:
        """One-shot structured-output reply against ``schema``.

        Mirrors ``Reasoner.step_structured`` byte-for-byte; only the
        ``transport_kind`` tag differs so the dashboard can attribute
        grader calls.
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
            "transport_kind": "grader",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        self._watch(kwargs, "grader.step_structured")
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("grader"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            site="grader.step_structured",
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
                f"grader structured step returned empty content "
                f"(finish_reason={choice.finish_reason})"
            )
        try:
            parsed = parse_structured_json(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"grader structured step produced non-JSON: {e}; text={text[:500]!r}"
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
            "transport_kind": "grader",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        self._watch(kwargs, "grader.step_tools")
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("grader"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            tools=tools,
            site="grader.step_tools",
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
                "grader server returned %d tool_call(s) with unregistered "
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
                "grader recovered %d tool_call(s) from reasoning (names=%s)",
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
