"""Reasoner LLM context for one reasoner.

The reasoner is one persistent message history per reasoner. The
orchestrator appends a homework packet at each stage transition (see
``homework_packets.py``); the critic's critiques are appended as
user-role messages between packets. The reasoner replies through three
modes:

  - ``step_structured(schema)``: one-shot structured-output reply
    against a JSON schema. Used in Stage 1 (rough plan) and as the
    final-submission shape in Stage 3.
  - ``step_tools(tools, ctx, on_tool_call=...)``: one tool-using turn.
    Returns either a ``"tool_call"`` event (the orchestrator dispatches
    the tool, appends the result, and calls ``step_tools`` again) or a
    ``"text"`` event when the reasoner emits a plain reply.
  - ``record_critique(message)``: append a critic critique as a
    user-role message before the next reasoner step.

The reasoner only knows its own context. The critic operates on a
separate context and reads only the reasoner's user-visible turns.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from worlds.search.llm.compactor import budget_for, compact_transcript
from worlds.llm.http import CallCancelled, _chat_completions_raw
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.vendor.qwen3coder_tool_parser import (
    extract_tool_calls as _qwen3coder_extract_tool_calls,
    mint_tool_call_id as _qwen3coder_mint_tool_call_id,
)
from worlds.search.parse_compile.repair import (
    RepairFinding,
    RepairPolicy,
    run_with_repairs,
)

log = logging.getLogger(__name__)


def _normalize_tool_call_arguments(tc: dict) -> dict:
    """Return a copy of ``tc`` whose ``function.arguments`` parses as a JSON
    mapping.

    The Qwen3 chat template renders ``tool_call.arguments|items``; vLLM's
    ``chat_utils._postprocess_messages`` ``json.loads``-es a non-empty
    arguments string into a dict before templating, then raises if the
    JSON is malformed and 400s when the decoded value is not a mapping.
    ``tool_choice="auto"`` does not engage xgrammar, so the model can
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


def _recover_tool_calls_from_text(
    text: str, tools: list[dict], registered_names: set[str]
) -> list[dict]:
    """Recover qwen3_coder XML tool-call envelopes from ``text``.

    Uses the vendored upstream qwen3_coder parser (vLLM /
    Qwen3-Coder-30B-A3B's Apache-2.0 ``qwen3coder_tool_parser.py``,
    trimmed to non-streaming). vLLM 0.19's reasoning parser captures
    everything before ``</think>`` into ``reasoning_content``; the
    server-side tool parser only sees post-``</think>``. When the
    model emits a tool_call envelope inside ``<think>``, the call
    surfaces as ``content=""``, ``tool_calls=[]``. We re-parse the
    full reasoning + content here with the same parser the server
    uses. See vLLM #39056 and Qwen3 #1817.

    Only envelopes whose function name is in ``registered_names`` are
    returned — the dispatcher must not invoke a tool the reasoner was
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


_REASONER_SYSTEM_PROMPT = """\
You are one of several reasoners interpreting a drone search
instruction. Each reasoner is a different reading of the same
instruction, run on its own context. Two stages: INTEL, then TOOLS +
TOUR PLAN (graph + open-vocabulary segmentation lookups followed by a
structured tour-plan commit). A critic reviews each stage and either
critiques you (you revise within the stage) or advances you (the next
homework packet arrives as a user turn).

Reply in the format the current packet asks for:

  - Stage 1: one structured JSON object matching the requested schema.
  - Stage 2 (TOOLS): tool calls in waves. Reasoning lives inside
    <think>. On the visible channel emit a parallel ``tool_calls``
    array — wave 1: every plan-determined search at once; wave 2:
    every context lookup on the returned ids at once — or, when
    ready, the terminal ``done_querying`` call. A turn that issues a
    lone call whose arguments were already knowable from your Stage-1
    plan is a wasted round-trip. Prose between tool calls is not
    required — the critic reads your tool history directly.
  - Stage 2 (TOUR PLAN): one structured-output call against
    ``submit_tour_plan`` carrying the resolved/unresolved bindings,
    the question forest, and the per-observation view intent.

When reasoning inside <think> ... </think>, keep each thinking step to
a minimum draft of about 5 words. Reach a decision quickly. Do not
restate the plan, do not enumerate alternatives you already rejected,
do not loop. Long internal monologues hurt: every Stage-2 tool call is
on a tight latency budget, so trade off depth for speed.

Feature binding:

  - The world-state surface is one node set; each node is tagged
    ``prior`` (from the map), ``runtime`` (detected in flight), or
    ``prior_confirmed`` (a map feature an in-flight detection has
    confirmed). At preflight every node is ``prior``. OSM-derived
    nodes (e.g. ``road_*``) carry a ``name`` (street name); catalogue
    nodes (e.g. ``cityref_*``) carry a generic ``name`` (often
    ``"Building"``) plus footprint geometry — ground them by spatial
    query and relation to named anchors, not by lexical name match.
  - Prefer binding the target to a single catalogue node found via
    spatial queries against grounded anchors (e.g. a building adjacent
    to two named roads) over binding to the pair of intersecting roads
    themselves. Roads are good anchor evidence; they are not the target
    when a building catalogue entry exists at the operator's described
    location.
  - Bind the target to a ``prior`` or ``prior_confirmed`` node when
    one exists at the described location — those carry stable footprint
    geometry the tour and examiner act on. A ``prior_confirmed`` node
    keeps its map id; bind to that id, not to the detection (the
    surface already folds the detection away). A standalone ``runtime``
    node is a valid binding when no map feature covers the referent.

At Stage 2 (TOUR PLAN), classify each verification predicate by its
required camera band before emitting observations. Group predicates
per target by band and emit one observation per (target, band)
bundle; the attribute-class table in the tour-plan packet is the
canonical mapping. An observation whose ``view_intent`` disagrees
with any of its questions cannot satisfy the disagreeing question
at the resolved pose.
"""


def _format_sensor_system_message(description: str) -> str:
    """Return the per-run sensor-rig block appended to the constant reasoner
    system prompt. vLLM's Qwen3 chat-template wrapper rejects requests
    with more than one ``role=system`` message ("System message must be
    at the beginning"), so this block is fused into the single system
    message at ``Reasoner`` construction time rather than appended as
    a second turn."""
    return (
        "Sensor rig (active for this run):\n"
        f"{description.strip()}\n\n"
        "When you choose `sam_concepts` in Stage 1, restrict yourself to "
        "concepts this rig can actually observe. Concepts the rig cannot "
        "see produce empty SAM responses and waste a round trip."
    )


@dataclass
class Reasoner:
    """Persistent message history for one reasoner's reasoner LLM."""

    vllm_url: str
    model: str
    api_key: str = "EMPTY"
    timeout: float = 240.0
    seed: int | None = None
    reasoner_index: int | None = None
    messages: list[dict] = field(default_factory=list)
    sensor_description: str = ""
    cancel_event: threading.Event | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            content = _REASONER_SYSTEM_PROMPT
            if self.sensor_description.strip():
                content = (
                    content
                    + "\n\n"
                    + _format_sensor_system_message(self.sensor_description)
                )
            self.messages.append({"role": "system", "content": content})

    # ------------------------------------------------------------------
    # Message-history helpers
    # ------------------------------------------------------------------

    def append_user(self, content: str) -> None:
        """Append a user-role turn (homework packet or critic critique)."""
        self.messages.append({"role": "user", "content": content})

    def append_repair(self, message: str) -> None:
        """Append a system-level repair turn for a known LLM-protocol miss.

        Distinct from ``record_critique``: a repair message addresses a
        protocol violation by the model (prose-emitted call, duplicate
        call, malformed envelope) — issues the critic should not waste
        a critique round on. The orchestrator counts repair rounds
        separately so that repair traffic does not consume the critic's
        critique budget.
        """
        body = f"[Repair] {message.strip()}"
        self.append_user(body)

    def record_critique(
        self,
        message: str,
        *,
        grounded_feature_ids: list[str] | None = None,
    ) -> None:
        """Append a critic critique to the reasoner's context.

        ``grounded_feature_ids`` is an optional list of feature ids the
        reasoner has already surfaced through ``search_features`` /
        ``get_feature_context`` this run. When non-empty, a short
        reminder line is prefixed so the model keeps prior groundings
        load-bearing across the critique loop instead of restarting
        from scratch each round.
        """
        critique = message.strip()
        body = f"[Critic critique] {critique}"
        if grounded_feature_ids:
            shown = ", ".join(grounded_feature_ids[:12])
            suffix = " ..." if len(grounded_feature_ids) > 12 else ""
            body = (
                f"[Reminder] Feature ids you have already grounded this run: "
                f"{shown}{suffix}\n{body}"
            )
        self.append_user(body)

    def last_assistant_text(self) -> str:
        """Return the most recent assistant turn's content (or ``''``)."""
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                # OpenAI tool-call messages have content=None and tool_calls populated;
                # surface the tool-call summary instead.
                tcs = msg.get("tool_calls") or []
                if tcs:
                    parts = []
                    for tc in tcs:
                        fn = (tc.get("function") or {}).get("name") or "?"
                        args = (tc.get("function") or {}).get("arguments") or ""
                        parts.append(f"[tool_call:{fn}] {args}")
                    return "\n".join(parts)
                return ""
        return ""

    # ------------------------------------------------------------------
    # Step modes
    # ------------------------------------------------------------------

    def step_structured(
        self, schema: dict, *, schema_name: str = "stage_output"
    ) -> dict:
        """One-shot structured-output reply against ``schema``.

        Appends the parsed JSON object to the message history as the
        assistant turn (verbatim string content) and returns the parsed
        dict.
        """
        # Sampling lives in `llm_transport.sampling.thinking_sampling_kwargs`
        # so reasoner structured, reasoner tools, and critic review stay
        # in lock-step. See that module's docstring for the empty-turn
        # rationale (min_p floor + <|im_end|> logit_bias).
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
            "transport_kind": "reasoner",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("stage2_3"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            site="reasoner.step_structured",
            transport_subagent_id=sub_id,
        )
        if self.cancel_event is not None:
            if self.cancel_event.is_set():
                raise CallCancelled(
                    "reasoner.step_structured: cancel_event set before dispatch"
                )
            kwargs["cancel_event"] = self.cancel_event

        resp = _chat_completions_raw(
            self.vllm_url, self.api_key, **kwargs
        )
        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text.strip():
            raise ValueError(
                f"reasoner structured step returned empty content "
                f"(finish_reason={choice.finish_reason})"
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"reasoner structured step produced non-JSON: {e}; text={text[:500]!r}"
            ) from e
        # Round-trip the reasoning channel back to the model on the next
        # request, matching OpenCode's `interleaved` pattern: prior
        # thinking is preserved on the assistant turn so vLLM's Qwen3
        # chat template renders it as `<think>...</think>` in the next
        # prompt. Empty string (rather than absent key) keeps the field
        # shape stable across turns and across models that require it
        # (e.g. DeepSeek). Field name matches vLLM's chat-completions
        # extension key.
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
        """One tool-using turn. Returns a dict describing the model's reply.

        Returned shape:
            {"kind": "tool_call", "tool_calls": [...], "raw_message": {...}}
            {"kind": "text", "content": "<assistant text>"}

        On ``"tool_call"`` the orchestrator dispatches each tool, appends
        the tool-result message, and calls ``step_tools`` again. On
        ``"text"`` the orchestrator hands control to the critic.
        """
        # Same sampling envelope as the structured path; see
        # `llm_transport.sampling.thinking_sampling_kwargs`.
        kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "model": self.model,
            "messages": self.messages,
            **thinking_sampling_kwargs(temperature=1.0),
            "tools": tools,
            "tool_choice": tool_choice,
            "transport_kind": "reasoner",
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        sub_id = (
            str(self.reasoner_index) if self.reasoner_index is not None else None
        )
        if sub_id is not None:
            kwargs["transport_subagent_id"] = sub_id
        kwargs["messages"] = compact_transcript(
            self.messages,
            target_input_tokens=budget_for("stage2_3"),
            model=self.model,
            vllm_url=self.vllm_url,
            api_key=self.api_key,
            tools=tools,
            site="reasoner.step_tools",
            transport_subagent_id=sub_id,
        )
        if self.cancel_event is not None:
            if self.cancel_event.is_set():
                raise CallCancelled(
                    "reasoner.step_tools: cancel_event set before dispatch"
                )
            kwargs["cancel_event"] = self.cancel_event

        resp = _chat_completions_raw(
            self.vllm_url, self.api_key, **kwargs
        )
        choice = resp.choices[0]
        msg = choice.message
        # Reconstruct the assistant message dict for history. The
        # `reasoning_content` field is preserved on every assistant
        # turn so the next request body carries prior thinking back to
        # vLLM's Qwen3 chat template (OpenCode's `interleaved` pattern).
        # Empty string when the model returned none — keeps the field
        # shape stable across turns.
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
                _normalize_tool_call_arguments(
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
            # vLLM's tool parser sometimes returns malformed function
            # names that are fragments of the XML envelope itself
            # (e.g. ``query_runtime_graph</parameter<detection_id``).
            # Treat any unregistered name as a parser failure and fall
            # through to the vendored re-parse, which sees the full
            # structured stream and pairs function/parameter tags
            # reliably.
            log.info(
                "reasoner server returned %d tool_call(s) with unregistered "
                "names, dropping and re-parsing transcript (names=%s)",
                len(server_calls),
                [tc["function"]["name"][:80] for tc in server_calls],
            )
        text = msg.content or ""
        # vLLM's reasoning parser strips everything before </think> into
        # ``message.reasoning_content``; the tool parser only sees
        # post-</think>. When the model emitted a Qwen-native
        # <tool_call>...</tool_call> envelope inside <think>, or when
        # the server-side tool parser dropped a malformed envelope,
        # recover it here so the call still fires instead of surfacing
        # as an empty turn. See vLLM #39056.
        recovered = _recover_tool_calls_from_text(
            reasoning_text, tools, registered
        ) + _recover_tool_calls_from_text(text, tools, registered)
        if recovered:
            recovered = [_normalize_tool_call_arguments(tc) for tc in recovered]
            assistant_msg["content"] = text
            assistant_msg["tool_calls"] = recovered
            self.messages.append(assistant_msg)
            log.info(
                "recovered %d tool_call(s) from reasoning (names=%s)",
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

    def revoke_last_tool_call(self, tool_call_id: str) -> bool:
        """Drop the tool-result for ``tool_call_id`` and the assistant turn
        that emitted it.

        Used when the orchestrator demotes a dispatched terminal (e.g. a
        ``record_evidence`` with no rationale or no leader). Leaving the
        demoted assistant + tool pair in history keeps re-tokenising a
        call the framework already rejected and offers the model no
        error signal (the dispatch ack reads ``acknowledged: true``); a
        clean revoke is what the next ``step_tools`` should see.

        If the assistant turn carried sibling tool_calls whose results
        are still in history, rewrite it to keep those siblings instead
        of dropping the whole turn. Returns True when a pair was
        revoked, False when nothing matched.
        """
        if not tool_call_id:
            return False
        tool_idx = -1
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m.get("role") == "tool" and m.get("tool_call_id") == tool_call_id:
                tool_idx = i
                break
        if tool_idx < 0:
            return False
        asst_idx = -1
        for i in range(tool_idx - 1, -1, -1):
            m = self.messages[i]
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if tc.get("id") == tool_call_id:
                    asst_idx = i
                    break
            if asst_idx >= 0:
                break
        if asst_idx < 0:
            return False
        self.messages.pop(tool_idx)
        asst = self.messages[asst_idx]
        remaining = [
            tc for tc in (asst.get("tool_calls") or []) if tc.get("id") != tool_call_id
        ]
        if remaining:
            asst["tool_calls"] = remaining
        else:
            self.messages.pop(asst_idx)
        return True


# ---------------------------------------------------------------------------
# Structured-output helper
# ---------------------------------------------------------------------------
#
# One call to vLLM with ``response_format`` set to a strict JSON schema.
# The qwen3 reasoning parser routes the ``<think>...</think>`` span into
# ``message.reasoning_content`` so xgrammar's strict-mode grammar engages
# only on the post-``</think>`` JSON span. The model reasons freely
# inside ``<think>``, then commits the schema-conformant JSON.


def format_to_schema(
    *,
    vllm_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    schema: dict,
    schema_name: str,
    timeout: float = 600.0,
    seed: int | None = None,
    reasoner_index: int | None = None,
    site: str = "format_to_schema",
    transport_kind: str = "reasoner",
    cancel_event: threading.Event | None = None,
    max_tokens: int | None = None,
) -> dict:
    """Run a thinking-mode structured-output call against ``schema``.

    ``messages`` is the entire conversation the call sees. Sampling
    uses ``thinking_sampling_kwargs(temperature=1.0)``: the model
    reasons inside ``<think>`` and commits the schema-conformant JSON
    after ``</think>``. The system prompt at the head of ``messages``
    must include a Chain-of-Draft instruction telling the model to
    keep thinking steps to short drafts and emit the JSON after
    ``</think>``; every site's system prompt already does.

    Raises ``ValueError`` on empty / non-JSON output (caller retries).
    """
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "model": model,
        "messages": messages,
        **thinking_sampling_kwargs(temperature=1.0),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
                "strict": True,
            },
        },
        "transport_kind": transport_kind,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if seed is not None:
        kwargs["seed"] = seed
    sub_id = str(reasoner_index) if reasoner_index is not None else None
    if sub_id is not None:
        kwargs["transport_subagent_id"] = sub_id
    if cancel_event is not None:
        if cancel_event.is_set():
            raise CallCancelled(f"{site}: cancel_event set before dispatch")
        kwargs["cancel_event"] = cancel_event

    resp = _chat_completions_raw(vllm_url, api_key, **kwargs)
    choice = resp.choices[0]
    text = choice.message.content or ""
    if not text.strip():
        raise ValueError(
            f"{site}: empty content (finish_reason={choice.finish_reason})"
        )
    # Use raw_decode rather than json.loads so a trailing prose tail
    # after the JSON object does not fail the parse. xgrammar enforces
    # the object but does not enforce stop-at-end-of-object, so the
    # model occasionally trails extra commentary. raw_decode parses
    # the first complete JSON value and ignores the rest.
    decoder = json.JSONDecoder()
    stripped = text.lstrip()
    try:
        parsed, _end = decoder.raw_decode(stripped)
    except json.JSONDecodeError as e:
        raise ValueError(f"{site}: non-JSON content: {e}; text={text[:500]!r}") from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"{site}: top-level value is {type(parsed).__name__}, expected object; "
            f"text={text[:500]!r}"
        )
    return parsed


# ---------------------------------------------------------------------------
# Repair-aware structured-output helper
# ---------------------------------------------------------------------------


def format_to_schema_with_repair(
    *,
    vllm_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    schema: dict,
    schema_name: str,
    timeout: float = 600.0,
    seed: int | None = None,
    reasoner_index: int | None = None,
    site: str = "format_to_schema_with_repair",
    max_attempts: int = 8,
    transport_kind: str = "reasoner",
    cancel_event: threading.Event | None = None,
    max_tokens: int | None = None,
) -> dict:
    """``format_to_schema`` with an informed repair retry on non-JSON output.

    xgrammar enforces the schema during generation, but two failure
    modes can leak through:

      - Unescaped internal quote inside a string value ends the value
        early (e.g. reasoning="...the \"corner\" location" emitted
        without backslashes; the second `"` closes the string).
      - Token-boundary mismatch where the decoder outpaces the
        grammar and emits a malformed key (`transforms":` with no
        opening quote).

    Each repair turn appends the malformed text + the parser's
    complaint to the user message and asks for a corrected JSON
    object. The repair pass is informed (it sees what failed and
    why); blind re-runs on the same messages tend to reproduce the
    same failure because the seed + grammar state are
    deterministic-ish at the server.

    Transport-level errors (httpx) are NOT retried here — let the
    caller decide whether to retry the network. Only ``ValueError``
    from the underlying ``format_to_schema`` triggers a repair pass.

    Returns the parsed object on success. Raises the last
    ``ValueError`` after ``max_attempts``; raises any non-``ValueError``
    exception immediately.
    """
    policy = RepairPolicy(
        # Eight attempts: the documented bug class is unescaped-quote +
        # token-boundary mismatch from xgrammar; the existing cap has
        # historically covered the failure mode.
        site="format_to_schema",
        max_attempts=max_attempts,
        template="json-malformed",
        transcript_kind="format_to_schema_repair",
    )
    # The standalone wrapper owns its own conversation list; repair
    # turns mutate this slot in place rather than calling
    # ``reasoner.append_repair``. The driver's contract over
    # ``commit_repair`` is what makes both shapes fit one primitive.
    cur_messages_slot: list[list[dict]] = [list(messages)]
    last_exc_holder: list[ValueError | None] = [None]

    def fire(attempt: int) -> dict | None:
        if cancel_event is not None and cancel_event.is_set():
            raise CallCancelled(f"{site}: cancel_event set before attempt {attempt}")
        try:
            return format_to_schema(
                vllm_url=vllm_url,
                api_key=api_key,
                model=model,
                messages=cur_messages_slot[0],
                schema=schema,
                schema_name=schema_name,
                timeout=timeout,
                seed=(seed + attempt - 1) if seed is not None else None,
                reasoner_index=reasoner_index,
                site=f"{site}#attempt={attempt}",
                transport_kind=transport_kind,
                cancel_event=cancel_event,
                max_tokens=max_tokens,
            )
        except ValueError as exc:
            last_exc_holder[0] = exc
            return None

    def validate(payload: dict | None) -> list[RepairFinding]:
        if payload is not None:
            return []
        err = last_exc_holder[0]
        err_msg = str(err) if err is not None else "(no parser detail)"
        return [
            RepairFinding(
                kind="json_malformed",
                explanation=err_msg,
            )
        ]

    def commit_repair(message: str, attempt: int) -> None:
        # The render produces the full body (with the leading "[Repair
        # pass]" line); append directly as a user turn rather than
        # routing through ``Reasoner.append_repair`` because this
        # wrapper has no reasoner.
        del attempt
        cur_messages_slot[0] = list(messages) + [{"role": "user", "content": message}]

    payload, findings = run_with_repairs(
        fire=fire,
        validate=validate,
        commit_repair=commit_repair,
        policy=policy,
        rid_tag=site,
    )
    if not findings:
        return payload  # type: ignore[return-value]
    last_exc = last_exc_holder[0]
    assert last_exc is not None
    raise last_exc
