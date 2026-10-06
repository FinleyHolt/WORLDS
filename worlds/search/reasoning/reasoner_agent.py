"""A Reasoner's persistent conversation (§III-C, Algorithm 1 lines 2–3 and 10).

One :class:`Reasoner` per launched Reasoner: one message history under the
Reasoner system prompt (plus the run's sensor rig), carried from Interpret
through Ground and Ask and on through every stop round of the episode.
Stage transitions are driven entirely by the orchestrator
(``reasoner_loop``): it appends a stage packet at each transition (see
``packets.py``) and, when a reply misses the wire protocol, a deterministic
``[Repair]`` turn (see ``repair_turns.py``). The Reasoner replies through the
two step modes it shares with the Examiner (``chat_agent.ChatAgent``):

  - ``step_structured(schema)``: one structured-output reply, Interpret's
    plan and Ask's tour plan.
  - ``step_tools(tools)``: one tool-using turn, Ground's Find/Inspect loop
    and the stop round's ``record_evidence``.

The Reasoner only knows its own context; stage advancement and validation
live in the orchestrator, not in this class. :func:`format_to_schema` and
:func:`format_to_schema_with_repair` are the history-free structured call
the Judge makes.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

from worlds.llm.http import CallCancelled, chat_completions_raw, reasoner_timeout_s
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.search.reasoning.chat_agent import ChatAgent
from worlds.search.reasoning.repair import (
    RepairFinding,
    RepairPolicy,
    run_with_repairs,
)


_REASONER_SYSTEM_PROMPT = """\
You are one of several reasoners interpreting a drone search
instruction. Each reasoner is a different reading of the same
instruction, run on its own context. Three stages: INTERPRET, GROUND
(graph lookups), then ASK (a structured tour-plan commit).
The orchestrator advances you from stage to stage: the next packet
arrives as a user turn, and a reply that misses the format a packet
asks for gets a [Repair] turn naming what to fix.

Reply in the format the current packet asks for:

  - Stage 1 (INTERPRET): one JSON object matching the requested schema.
  - Stage 2 (GROUND): tool calls in waves. Reasoning lives inside
    <think>. On the visible channel emit a parallel ``tool_calls``
    array — wave 1: every plan-determined search at once; wave 2:
    every context lookup on the returned ids at once — or, when
    ready, the terminal ``done_querying`` call. A turn that issues a
    lone call whose arguments were already knowable from your Stage-1
    plan is a wasted round-trip. Prose between tool calls is not
    required.
  - Stage 3 (ASK): one JSON object matching the requested schema,
    carrying the resolved/unresolved bindings, the question forest,
    and the observations.
  - At each stop a STOP DECISION packet is answered with
    record_evidence or a one-line text reply (carry on).

When reasoning inside <think> ... </think>, keep each thinking step to
a minimum draft of about 5 words. Reach a decision quickly. Do not
restate the plan, do not enumerate alternatives you already rejected,
do not loop. Long internal monologues hurt: every Stage-2 tool call is
on a tight latency budget, so trade off depth for speed.

Feature binding:

  - The world-state surface is one node set; each node is tagged
    ``prior`` (from the map), ``runtime`` (detected in flight), or
    ``prior_confirmed`` (a map feature the drone has looked at, its
    colour read off its footprint). At preflight every node is ``prior``. Named OSM nodes
    (a ``roads_*`` street, a ``pois_*`` shop) carry a ``name``; unnamed
    ``buildings_*`` carry the generic ``Building [<fid>]`` plus footprint
    geometry — ground them by spatial query and relation to named
    anchors, not by lexical name match.
  - Prefer binding the target to a single catalogue node found via
    spatial queries against grounded anchors (e.g. a building adjacent
    to two named roads) over binding to the pair of intersecting roads
    themselves. Roads are good anchor evidence; they are not the target
    when a building catalogue entry exists at the operator's described
    location.
  - Bind the target to a ``prior`` or ``prior_confirmed`` node when
    one exists at the described location — those carry stable footprint
    geometry the tour and examiner act on. A ``runtime`` detection is
    its own row beside the map feature it sits on: when the operator's
    target is a discrete object (a car, a person, a piece of equipment)
    bind to the detection, and when it is a place or structure bind to
    the map feature. A standalone ``runtime``
    node is a valid binding when no map feature covers the referent.

At Stage 3 (ASK), every stop sees its objects straight down,
north-up: ask questions a top-down view can answer (the sensor rig
says which).
"""


def _format_sensor_system_message(description: str) -> str:
    """Return the per-run sensor-rig block appended to the constant reasoner
    system prompt. A chat template may reject requests with more than
    one ``role=system`` message ("System message must be at the
    beginning"), so this block is fused into the single system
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
class Reasoner(ChatAgent):
    """One Reasoner's persistent message history."""

    role = "reasoner"

    vllm_url: str
    model: str
    api_key: str = "EMPTY"
    timeout: float = field(default_factory=reasoner_timeout_s)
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

    def step_structured(
        self, schema: dict, *, schema_name: str = "stage_output"
    ) -> dict:
        """One-shot structured-output reply against ``schema``
        (:meth:`ChatAgent.step_structured`)."""
        return super().step_structured(schema, schema_name=schema_name)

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
# One call to the serve with ``response_format`` set to a strict JSON schema.
# The serve's reasoning parser routes the ``<think>...</think>`` span into
# ``message.reasoning_content`` so the strict-mode grammar engages only on
# the post-``</think>`` JSON span. The model reasons freely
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
    _sampling = thinking_sampling_kwargs(temperature=1.0)
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "model": model,
        "messages": messages,
        **_sampling,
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

    resp = chat_completions_raw(vllm_url, api_key, **kwargs)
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

    Transport-level errors (httpx) are NOT retried here; let the
    caller decide whether to retry the network. Only ``ValueError``
    from the underlying ``format_to_schema`` triggers a repair pass.

    Returns the parsed object on success. Raises the last
    ``ValueError`` after ``max_attempts``; raises any non-``ValueError``
    exception immediately.
    """
    policy = RepairPolicy(
        # Eight attempts: the documented bug class is unescaped-quote +
        # token-boundary mismatch from xgrammar, and eight retries are
        # enough to clear that failure mode.
        site="format_to_schema",
        max_attempts=max_attempts,
        template="json-malformed",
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
    )
    if not findings:
        return payload  # type: ignore[return-value]
    last_exc = last_exc_holder[0]
    assert last_exc is not None
    raise last_exc
