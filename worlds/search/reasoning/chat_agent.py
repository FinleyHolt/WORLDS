"""The chat turn every Reasoner and the Examiner take (§III-C, Algorithm 1 lines 2–3 and 9–10).

A Reasoner (``reasoner_agent.Reasoner``) and the Examiner
(``examiner_agent.ExaminerAgent``) are each one persistent message history
driven by an orchestrator, and both reply through the same two step modes:

  - ``step_tools(tools)``: one tool-using turn. The reply is a ``"tool_call"``
    event (the orchestrator dispatches the calls, appends each result with
    ``append_tool_result`` and steps again) or a ``"text"`` event.
  - ``step_structured(schema)``: one structured reply against a strict JSON
    schema (Interpret's plan, Ask's tour plan, the Examiner's verdict).

:class:`ChatAgent` is that turn, written once. Every call samples under
``thinking_sampling_kwargs``, compacts the history to the agent's budget
(``compactor.budget_for(role)``) and is tagged with the agent's ``role`` on
the flight log. A compaction is stored, so a history past its budget is
summarised once and its summary read on every later call until the history
outgrows the budget again (:meth:`ChatAgent._compacted`). A tool call joins
the history only after its arguments are
normalised to a JSON object (:func:`normalize_tool_call_arguments`): the
serve's chat template renders ``arguments|items``, so one malformed call left
in the history would have every later request refused with a 400. A call the
serve's tool parser missed or mangled is recovered from the reply text
(:func:`recover_tool_calls_from_text`).
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, ClassVar

from worlds.llm.http import CallCancelled, chat_completions_raw
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.structured_json import parse_structured_json
from worlds.llm.vendor.qwen3coder_tool_parser import (
    extract_tool_calls as _qwen3coder_extract_tool_calls,
    mint_tool_call_id as _qwen3coder_mint_tool_call_id,
)
from worlds.search.llm.compactor import budget_for, compact_transcript

log = logging.getLogger(__name__)


def normalize_tool_call_arguments(tc: dict) -> dict:
    """Return a copy of ``tc`` whose ``function.arguments`` parses as a JSON
    mapping.

    A chat template that renders ``tool_call.arguments|items`` needs a
    mapping: the serve ``json.loads``-es a non-empty arguments string into
    a dict before templating, then raises if the JSON is malformed and
    400s when the decoded value is not a mapping.
    ``tool_choice="auto"`` engages no grammar, so the model can
    emit envelopes whose ``arguments`` body is malformed JSON, valid
    JSON of the wrong shape, or a JSON-decoded scalar. Normalising at
    the point of history append keeps every subsequent dispatch's
    chat-template render safe.
    """
    fn = dict(tc.get("function") or {})
    raw = fn.get("arguments")
    if not isinstance(raw, str) or not raw.strip():
        fn["arguments"] = "{}"
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            fn["arguments"] = "{}"
        else:
            fn["arguments"] = json.dumps(parsed) if isinstance(parsed, dict) else "{}"
    out = dict(tc)
    out["function"] = fn
    return out


def recover_tool_calls_from_text(
    text: str, tools: list[dict], registered_names: set[str]
) -> list[dict]:
    """Recover qwen3_coder XML tool-call envelopes from ``text``.

    Uses the upstream qwen3_coder parser, vendored from vLLM /
    Qwen3-Coder-30B-A3B's Apache-2.0 ``qwen3coder_tool_parser.py`` and
    trimmed to non-streaming (``worlds/llm/vendor/README.md``). A serve's
    reasoning parser captures everything before ``</think>`` into
    ``reasoning_content``; the server-side tool parser only sees
    post-``</think>``. When the model emits a tool_call envelope inside
    ``<think>``, the call surfaces as ``content=""``, ``tool_calls=[]``.
    We re-parse the full reasoning + content here.

    Only envelopes whose function name is in ``registered_names`` are
    returned; the dispatcher must not invoke a tool the agent was
    not offered.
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


class ChatAgent:
    """One agent's message history and its two step modes.

    A subclass is a dataclass carrying the fields below and names its
    ``role`` (``"reasoner"`` or ``"examiner"``): the flight log's
    ``transport_kind``, the compaction budget, the compaction and cancel
    sites (``<role>.step_tools``, ``<role>.step_structured``) and the error
    text of a structured reply that does not parse all derive from it.
    """

    role: ClassVar[str]

    vllm_url: str
    model: str
    api_key: str
    timeout: float
    seed: int | None
    reasoner_index: int | None
    messages: list[dict]
    #: Setting it aborts the call in flight and refuses the next.
    cancel_event: threading.Event | None
    #: The last compaction: the turns of ``messages`` it covered, and the
    #: messages it returned for them (``_compacted``).
    _compaction: tuple[list[dict], list[dict]] | None = None

    # ------------------------------------------------------------------
    # Message-history helpers
    # ------------------------------------------------------------------

    def append_user(self, content: str) -> None:
        """Append a user-role turn (a stage packet, the Examiner's bundle)."""
        self.messages.append({"role": "user", "content": content})

    def append_repair(self, message: str) -> None:
        """Append a ``[Repair]`` turn for a known LLM-protocol miss.

        A repair message addresses a protocol violation by the model
        (prose-emitted call, duplicate call, malformed envelope). The
        orchestrator counts repair rounds separately so repair traffic
        does not consume the agent's tool-turn budget.
        """
        body = f"[Repair] {message.strip()}"
        self.append_user(body)

    def append_tool_result(self, tool_call_id: str, name: str, result: Any) -> None:
        """Append a tool-result message after dispatching a tool call.

        ``dispatch_tool`` returns a pre-serialised JSON string; non-string
        results (test fixtures, custom dispatchers) are JSON-encoded here.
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

    # ------------------------------------------------------------------
    # Step modes
    # ------------------------------------------------------------------

    def step_structured(self, schema: dict, *, schema_name: str) -> dict:
        """One-shot structured-output reply against ``schema``.

        Appends the reply to the message history as the assistant turn
        (verbatim string content) and returns the parsed object. Raises
        ``ValueError`` on empty or non-JSON content.
        """
        resp = self._post(
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": schema,
                        "strict": True,
                    },
                },
            },
            site=f"{self.role}.step_structured",
        )
        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text.strip():
            raise ValueError(
                f"{self.role} structured step returned empty content "
                f"(finish_reason={choice.finish_reason})"
            )
        try:
            parsed = parse_structured_json(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"{self.role} structured step produced non-JSON: {e}; text={text[:500]!r}"
            ) from e
        # Round-trip the reasoning channel back to the model on the next
        # request (interleaved thinking): prior thinking is preserved on
        # the assistant turn so the chat template renders it as
        # `<think>...</think>` in the next prompt. Empty string (rather
        # than absent key) keeps the field shape stable across turns and
        # across models that require it. The field name is the
        # chat-completions extension key the serve reads.
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "reasoning_content": choice.message.reasoning or "",
            }
        )
        return parsed

    def step_tools(
        self,
        tools: list[dict],
        *,
        tool_choice: str | dict = "auto",
    ) -> dict:
        """One tool-using turn. Returns a dict describing the model's reply.

        Returned shape:
            {"kind": "tool_call", "tool_calls": [...], "raw_message": {...}}
            {"kind": "text", "content": "<assistant text>"}

        On ``"tool_call"`` the orchestrator dispatches each tool, appends
        the tool-result message, and calls ``step_tools`` again; on
        ``"text"`` it decides what the turn means for its stage.
        """
        resp = self._post(
            {"tools": tools, "tool_choice": tool_choice},
            site=f"{self.role}.step_tools",
            tools=tools,
        )
        msg = resp.choices[0].message
        # The ``reasoning_content`` field is preserved on every assistant
        # turn so the next request body carries prior thinking back to
        # the chat template (interleaved thinking). Empty string when the
        # model returned none; keeps the field shape stable across turns.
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
                normalize_tool_call_arguments(
                    {
                        "id": tc.id,
                        "type": tc.type or "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )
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
            # The serve's tool parser sometimes returns malformed function
            # names that are fragments of the XML envelope itself
            # (e.g. ``query_runtime_graph</parameter<detection_id``).
            # Treat any unregistered name as a parser failure and fall
            # through to the vendored re-parse, which sees the full
            # structured stream and pairs function/parameter tags
            # reliably.
            log.info(
                "%s server returned %d tool_call(s) with unregistered "
                "names, dropping and re-parsing transcript (names=%s)",
                self.role,
                len(server_calls),
                [tc["function"]["name"][:80] for tc in server_calls],
            )
        text = msg.content or ""
        # The serve's reasoning parser strips everything before </think>
        # into ``message.reasoning_content``; the tool parser only sees
        # post-</think>. When the model emitted a
        # <tool_call>...</tool_call> envelope inside <think>, or when
        # the server-side tool parser dropped a malformed envelope,
        # recover it here so the call still fires instead of surfacing
        # as an empty turn.
        recovered = recover_tool_calls_from_text(
            reasoning_text, tools, registered
        ) + recover_tool_calls_from_text(text, tools, registered)
        if recovered:
            recovered = [normalize_tool_call_arguments(tc) for tc in recovered]
            assistant_msg["content"] = text
            assistant_msg["tool_calls"] = recovered
            self.messages.append(assistant_msg)
            log.info(
                "%s recovered %d tool_call(s) from reasoning (names=%s)",
                self.role,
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

    # ------------------------------------------------------------------
    # The request
    # ------------------------------------------------------------------

    def _post(self, mode: dict[str, Any], *, site: str, tools: list[dict] | None = None):
        """Send the history with ``mode`` (the response format, or the tools
        and tool choice) under the shared sampling envelope, after compacting
        it to the role's budget. Refuses the call when the cancel event is
        already set."""
        # Sampling lives in `worlds.llm.sampling.thinking_sampling_kwargs`
        # so every agent's structured and tool turns stay in lock-step.
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "model": self.model,
            "messages": self.messages,
            **thinking_sampling_kwargs(temperature=1.0),
            **mode,
            "transport_kind": self.role,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        if self.cancel_event is not None:
            if self.cancel_event.is_set():
                raise CallCancelled(f"{site}: cancel_event set before dispatch")
            kwargs["cancel_event"] = self.cancel_event
        kwargs["messages"] = self._compacted(site=site, tools=tools, sub_id=sub_id)
        return chat_completions_raw(self.vllm_url, self.api_key, **kwargs)

    def _compacted(
        self, *, site: str, tools: list[dict] | None, sub_id: str | None
    ) -> list[dict]:
        """The history as the next request carries it, within the role's budget.

        A compaction's messages (its summary and the turns it kept) stand in
        for the turns it covered on every later call, with the turns appended
        since riding after them; only when that outgrows the budget is it
        compacted again, the earlier summary with it. A history that no
        longer begins with the covered turns (a round undone, a call revoked)
        is compacted afresh.
        """
        history = self.messages
        if self._compaction is not None:
            covered, compacted = self._compaction
            if len(covered) <= len(history) and all(
                a is b for a, b in zip(covered, history)
            ):
                history = compacted + history[len(covered):]
            else:
                self._compaction = None
        compact_kw: dict[str, Any] = {"tools": tools} if tools is not None else {}
        out = compact_transcript(
            history,
            target_input_tokens=budget_for(self.role),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            **compact_kw,
            site=site,
            transport_subagent_id=sub_id,
            cancel_event=self.cancel_event,
        )
        if out is not history:
            self._compaction = (list(self.messages), out)
        return out
