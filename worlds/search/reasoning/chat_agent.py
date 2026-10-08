"""The chat turn every Reasoner and the Examiner take (§III-C, Algorithm 1 lines 2–3 and 9–10).

A Reasoner and the Examiner are each one persistent message history driven
by an orchestrator, replying through two step modes: ``step_tools`` (one
tool-using turn) and ``step_structured`` (one reply against a strict JSON
schema). Every call samples under ``thinking_sampling_kwargs``, is compacted
to the role's budget (``compactor.budget_for``), and is tagged with the
agent's ``role`` on the flight log.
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
    """A copy of ``tc`` whose ``function.arguments`` is a JSON object
    (``"{}"`` when it was not).

    The chat template renders ``arguments|items``, so one malformed call
    left in the history would have every later request refused with a 400;
    ``tool_choice="auto"`` engages no grammar to prevent one.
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
    """Recover qwen3_coder XML tool-call envelopes from ``text`` with the
    vendored parser (``worlds/llm/vendor/README.md``), keeping only names in
    ``registered_names``.

    The serve's tool parser sees only the text after ``</think>``, so an
    envelope written inside ``<think>`` would otherwise surface as an empty
    turn.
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
    ``role`` (``"reasoner"`` or ``"examiner"``), from which the log tag,
    compaction budget and call sites derive.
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

    def append_user(self, content: str) -> None:
        """Append a user-role turn (a stage packet, the Examiner's bundle)."""
        self.messages.append({"role": "user", "content": content})

    def append_repair(self, message: str) -> None:
        """Append a ``[Repair]`` turn for a protocol miss by the model."""
        body = f"[Repair] {message.strip()}"
        self.append_user(body)

    def append_tool_result(self, tool_call_id: str, name: str, result: Any) -> None:
        """Append a tool-result message; a non-string result is JSON-encoded."""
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

    def step_structured(self, schema: dict, *, schema_name: str) -> dict:
        """One reply against ``schema``, appended to the history and parsed.
        Raises ``ValueError`` on empty or non-JSON content."""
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
            parsed, held_text = parse_structured_json(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"{self.role} structured step produced non-JSON: {e}; text={text[:500]!r}"
            ) from e
        # Interleaved thinking: the chat template renders prior reasoning
        # back as <think>...</think>; "" keeps the field shape stable. A draft
        # leaked ahead of the grammar-held answer is not replayed.
        self.messages.append(
            {
                "role": "assistant",
                "content": held_text,
                "reasoning_content": choice.message.reasoning or "",
            }
        )
        return parsed

    def step_tools(self, tools: list[dict]) -> dict:
        """One tool-using turn: ``{"kind": "tool_call", "tool_calls": [...]}``
        or ``{"kind": "text", "content": ...}``. A call the serve's tool
        parser missed or mangled is recovered from the reply text."""
        resp = self._post(
            {"tools": tools, "tool_choice": "auto"},
            site=f"{self.role}.step_tools",
            tools=tools,
        )
        msg = resp.choices[0].message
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
                return {"kind": "tool_call", "tool_calls": server_calls}
            # An unregistered name is a fragment of a mis-parsed XML
            # envelope; fall through to the vendored re-parse.
            log.info(
                "%s server returned %d tool_call(s) with unregistered "
                "names, dropping and re-parsing transcript (names=%s)",
                self.role,
                len(server_calls),
                [tc["function"]["name"][:80] for tc in server_calls],
            )
        text = msg.content or ""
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
            return {"kind": "tool_call", "tool_calls": recovered}
        assistant_msg["content"] = text
        self.messages.append(assistant_msg)
        return {"kind": "text", "content": text}

    def _post(self, mode: dict[str, Any], *, site: str, tools: list[dict] | None = None):
        """Send the compacted history with ``mode`` (response format, or
        tools) under the shared sampling envelope; refused when the cancel
        event is already set."""
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CallCancelled(f"{site}: cancel_event set before dispatch")
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "model": self.model,
            "messages": self._compacted(site=site, tools=tools, sub_id=sub_id),
            **thinking_sampling_kwargs(temperature=1.0),
            **mode,
            "transport_kind": self.role,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        if self.cancel_event is not None:
            kwargs["cancel_event"] = self.cancel_event
        return chat_completions_raw(self.vllm_url, self.api_key, **kwargs)

    def _compacted(
        self, *, site: str, tools: list[dict] | None, sub_id: str | None
    ) -> list[dict]:
        """The history as the next request carries it, within the role's budget.

        A stored compaction stands in for the turns it covered, with later
        turns appended, until that outgrows the budget again. A history that
        no longer begins with the covered turns (a revoked call) is
        compacted afresh.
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
        out = compact_transcript(
            history,
            target_input_tokens=budget_for(self.role),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            tools=tools,
            site=site,
            transport_subagent_id=sub_id,
            cancel_event=self.cancel_event,
        )
        if out is not history:
            self._compaction = (list(self.messages), out)
        return out
