"""Context compaction for the Reasoner's and the Examiner's calls.

When a call's chat-templated prompt exceeds its role's token budget
(:func:`budget_for`), :func:`compact_transcript` splits it into head (the
system message), middle and live tail, summarizes the middle in one call to
the same serve, and returns ``[head, summary, tail]``. Below budget it
returns the input list itself, so the shared prefix stays cache-identical
across parallel Reasoners.

A summarizer that answers with nothing falls back to a deterministic ladder
(:func:`_compact_deterministic`), which sheds text cheapest-first and
re-estimates after each step:

  1. fold every superseded byte-identical tool result to a pointer at the
     later copy;
  2. cut older ``search_features`` / ``get_feature_context`` results to their
     first ranked rows, with a census of what went;
  3. drop the oldest unpinned messages behind one ``[Compaction summary]``
     note; the operator instruction stays pinned and no live-tail message
     is dropped;
  4. raise :class:`CompactionInfeasible` when the head, instruction and live
     tail alone exceed the budget.

Steps 1-2 rewrite content in place, so only step 3 can touch the tool
protocol, and it drops through :func:`_trim_tail_to_closed_boundary`. Every
stub is deterministic bytes.

The summary call turns thinking off two ways, since a serve reads only its
own template's switch: ``reasoning_effort="none"`` (Inkling's template) and
``chat_template_kwargs.enable_thinking=False``. With ``enable_thinking``
alone, one Inkling-Small summary in three spent ``max_tokens`` thinking and
returned empty content.

``SEARCH_COMPACT_REASONER_BUDGET`` / ``SEARCH_COMPACT_EXAMINER_BUDGET`` set
the budgets; ``SEARCH_COMPACT_TOKENIZER_NAME`` overrides the tokenizer
(``worlds.llm.tokenizer``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any

from worlds.llm.http import chat_completions_raw, reasoner_timeout_s
from worlds.llm.sampling import thinking_sampling_kwargs
from worlds.llm.tokenizer import load_tokenizer

log = logging.getLogger(__name__)


# At or below this many messages a transcript is returned untokenized.
_CHEAP_GATE_MSG_COUNT = 4


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


_COMPACT_SYSTEM_PROMPT = """\
You are a transcript compactor for a drone-search agent. You will receive an
excerpt of an in-progress conversation between the agent (a Reasoner grounding
a natural-language search instruction in a map graph and planning the
questions a tour should answer, or an Examiner grading questions about one
object at a tour stop), the packets the orchestrator hands it, and its tool
results. Your job is to produce a faithful, dense summary so the conversation
can continue with the older turns dropped.

Preserve, in priority order:
  1. The operator instruction verbatim.
  2. Every resolved feature_id binding the agent has surfaced (id + the
     short label/category from the tool result), as a bulleted list.
  3. The leaf ids with text and referent_fid of the question forest the
     agent committed, one bullet each.
  4. The SAM concept union, verbatim.
  5. The agent's current plan and stage, and its latest commit (a tour
     plan, an evidence record, a verdict).
  6. The most recent tool calls and their results (tool name + canonicalized
     args + result summary), one bullet each.
  7. Any partial drafts of the questions or observations the agent has
     emitted.
  8. Constraints inferred from the user's instruction or earlier turns
     that bound the still-open question.

Do not invent. Do not fabricate feature_ids. If a binding is uncertain in the
source, mark it [uncertain] in the output. Output plain text under 1200 words,
structured as bulleted sections with the headings: "Operator instruction",
"Resolved bindings", "Question leaves", "SAM concept union", "Plan and
stage", "Latest commit", "Tool history", "Partial drafts", "Constraints".
"""


# ---------------------------------------------------------------------------
# Errors and the compaction log line
# ---------------------------------------------------------------------------


class CompactionInfeasible(RuntimeError):
    """No strategy can bring the prompt under target_input_tokens."""


class CompactionInvariantError(RuntimeError):
    """Post-compaction sweep found an orphan tool_call_id or a duplicate
    synthetic summary message."""


def _log_fired(site: str, input_tokens: int, output_tokens: int, summary_tokens: int,
               middle_msgs: int, tail_msgs: int, latency_s: float) -> None:
    """Log one compaction."""
    log.info(
        "%s",
        f"[compactor] fired site={site} "
        f"input_tokens={input_tokens} output_tokens={output_tokens} "
        f"summary_tokens={summary_tokens} "
        f"middle_msgs={middle_msgs} tail_msgs={tail_msgs} "
        f"latency_s={latency_s:.2f}",
    )


def _messages_for_tokenization(messages: list[dict]) -> list[dict]:
    """A copy of ``messages`` with tool-call ``arguments`` parsed from JSON
    strings to dicts, as the serve does before templating; a template's
    ``arguments | items`` filter fails on a string. For token estimation
    only."""
    out: list[dict] = []
    for m in messages:
        tcs = m.get("tool_calls")
        if not tcs:
            out.append(m)
            continue
        new_tcs: list[dict] = []
        for tc in tcs:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    parsed = {}
                new_fn = dict(fn)
                new_fn["arguments"] = parsed
                new_tcs.append({**tc, "function": new_fn})
            else:
                new_tcs.append(tc)
        out.append({**m, "tool_calls": new_tcs})
    return out


def estimate_input_tokens(
    messages: list[dict],
    *,
    model: str,
    tools: list[dict] | None = None,
) -> int:
    """The chat-templated input-token count the serve will see, generation
    prompt included. Raises when the tokenizer cannot load or the template
    cannot render; endpoint discovery renders every turn kind first."""
    tok = load_tokenizer(model)
    text = tok.apply_chat_template(
        _messages_for_tokenization(messages),
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
    )
    if not isinstance(text, str):
        text = "".join(text)
    ids = tok.encode(text, add_special_tokens=False)
    return len(ids)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _strip_thinking(text: str) -> str:
    """Drop any ``<think>...</think>`` block, for a serve with no reasoning
    parser."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _msg_content_to_str(msg: dict) -> str:
    """``msg["content"]`` as a string: ``""`` for ``None``, JSON for parts
    or dicts."""
    c = msg.get("content")
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return json.dumps(c, default=str)


def _trim_tail_to_closed_boundary(raw_tail: list[dict]) -> list[dict]:
    """``raw_tail`` without tool-protocol orphans: first every assistant
    turn whose tool calls are not all answered within it, then every tool
    result whose call is not in a kept earlier assistant turn. Returns a new
    list."""
    tail_tool_ids: set[str] = set()
    for m in raw_tail:
        if m.get("role") != "tool":
            continue
        tcid = m.get("tool_call_id")
        if tcid:
            tail_tool_ids.add(tcid)

    after_pass1: list[dict] = []
    for m in raw_tail:
        if m.get("role") == "assistant":
            tc_ids = {
                tc.get("id") for tc in (m.get("tool_calls") or []) if tc.get("id")
            }
            if tc_ids and not tc_ids.issubset(tail_tool_ids):
                continue
        after_pass1.append(m)

    seen_assistant_ids: set[str] = set()
    out: list[dict] = []
    for m in after_pass1:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                tc_id = tc.get("id")
                if tc_id:
                    seen_assistant_ids.add(tc_id)
            out.append(m)
        elif m.get("role") == "tool":
            if m.get("tool_call_id") in seen_assistant_ids:
                out.append(m)
        else:
            out.append(m)
    return out


def _render_compact_user(middle: list[dict]) -> str:
    """``middle`` as the plain-text excerpt the summarizer reads, contents
    and tool-call arguments verbatim."""
    lines: list[str] = ["=== Excerpt to summarize ==="]
    for msg in middle:
        role = msg.get("role", "?")
        content = _msg_content_to_str(msg)
        if role == "tool":
            tcid = msg.get("tool_call_id", "?")
            name = msg.get("name", "?")
            lines.append(f"[role:tool name={name} tool_call_id={tcid}]")
            lines.append(content)
        elif role == "assistant" and msg.get("tool_calls"):
            lines.append("[role:assistant]")
            if content:
                lines.append(content)
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tname = fn.get("name", "?")
                targs = fn.get("arguments", "")
                lines.append(f"  [tool_call name={tname}] args={targs}")
        else:
            lines.append(f"[role:{role}]")
            lines.append(content)
        lines.append("---")
    return "\n".join(lines)


def _validate_invariants(messages: list[dict]) -> None:
    """Raise :class:`CompactionInvariantError` on a tool result whose call
    is not in an earlier assistant message, or on two consecutive
    ``[Compaction summary]`` messages."""
    seen_ids: set[str] = set()
    last_was_compact_summary = False
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                tc_id = tc.get("id")
                if tc_id:
                    seen_ids.add(tc_id)
            last_was_compact_summary = False
            continue
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id not in seen_ids:
                raise CompactionInvariantError(
                    f"orphan tool message: tool_call_id={tc_id!r} has no "
                    f"matching earlier assistant tool_calls entry"
                )
            last_was_compact_summary = False
            continue
        if role == "user":
            content = _msg_content_to_str(msg)
            is_compact = content.startswith("[Compaction summary]")
            if is_compact and last_was_compact_summary:
                raise CompactionInvariantError(
                    "two consecutive synthetic [Compaction summary] user messages"
                )
            last_was_compact_summary = is_compact
            continue
        last_was_compact_summary = False


# ---------------------------------------------------------------------------
# Deterministic ladder (the fallback when the summarizer answers with nothing)
# ---------------------------------------------------------------------------


#: Rows kept when an older tool result is truncated (rows are ranked).
_KEEP_ROWS = 5

#: The tools whose results are row lists; calling one again re-reads the rows.
_ROW_TOOLS = frozenset({"search_features", "get_feature_context"})


def _fold_repeated_tool_results(body: list[dict], reach: int) -> tuple[list[dict], int]:
    """Rewrite every superseded byte-identical tool result to a pointer.

    A tool result is superseded when a later message in ``body`` carries the
    same ``(name, content)``. Only indices below ``reach`` are rewritten, so
    the live tail keeps its bytes. Returns (new_body, folded_count).
    """
    last_at: dict[tuple[str, str], int] = {}
    for i, m in enumerate(body):
        if m.get("role") == "tool":
            last_at[(m.get("name") or "", _msg_content_to_str(m))] = i

    out = list(body)
    folded = 0
    for i in range(min(reach, len(body))):
        m = body[i]
        if m.get("role") != "tool":
            continue
        name = m.get("name") or ""
        key = (name, _msg_content_to_str(m))
        if last_at.get(key, i) <= i:
            continue
        out[i] = {
            **m,
            "content": (
                f"[compacted: this {name} result is byte-identical to a later "
                f"one in this transcript; read that one]"
            ),
        }
        folded += 1
    return out, folded


def _cut_row_lists(
    node: object, keep: int, census: list[tuple[str, int, int]], path: str = ""
) -> object:
    """``node`` with every list longer than ``keep`` cut to its front.

    Walks dicts to any depth (``get_feature_context``'s relations are a dict
    of lists) but never into list items, so a kept row is whole. Appends
    ``(path, kept, total)`` to ``census`` per cut.
    """
    if isinstance(node, list):
        if len(node) > keep:
            census.append((path or "rows", keep, len(node)))
            return node[:keep]
        return node
    if isinstance(node, dict):
        return {
            k: _cut_row_lists(v, keep, census, f"{path}.{k}" if path else str(k))
            for k, v in node.items()
        }
    return node


def _truncate_rows(content: str, keep: int) -> str | None:
    """``content`` with every row list cut to its first ``keep`` rows plus a
    one-line census, or ``None`` when there is nothing to cut, it is not
    JSON, or the rewrite is not shorter (results arrive compact-serialised,
    so a cut of small rows can grow it).
    """
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, (list, dict)):
        return None

    census: list[tuple[str, int, int]] = []
    body = _cut_row_lists(data, keep, census)
    if not census:
        return None

    dropped = sum(total - kept for _, kept, total in census)
    where = ", ".join(f"{path} {kept}/{total}" for path, kept, total in census)
    rewritten = (
        json.dumps(body, default=str, separators=(",", ":"))
        + f"\n[compacted: kept the first rows of {where}; {dropped} dropped. "
        "Call the tool again to see them.]"
    )
    return rewritten if len(rewritten) < len(content) else None


def _truncatable_indices(body: list[dict], reach: int) -> list[int]:
    """Indices below ``reach`` holding a row-tool result, oldest first."""
    return [
        i
        for i in range(min(reach, len(body)))
        if body[i].get("role") == "tool" and (body[i].get("name") or "") in _ROW_TOOLS
    ]


def _compaction_note(dropped: int, folded: int, truncated: int) -> dict:
    """The synthetic user message that says what the ladder did."""
    parts = [f"dropped the {dropped} oldest messages"]
    if folded:
        parts.append(f"folded {folded} repeated tool results")
    if truncated:
        parts.append(f"truncated {truncated} older results to their first rows")
    return {
        "role": "user",
        "content": (
            "[Compaction summary]\n[deterministic] "
            + "; ".join(parts)
            + ". Call a lookup tool again to re-read anything dropped; it "
            "answers from the world state as it stands now."
        ),
    }


def _is_compaction_note(msg: dict) -> bool:
    return msg.get("role") == "user" and _msg_content_to_str(msg).startswith(
        "[Compaction summary]"
    )


def _with_note(body: list[dict], pinned: int, note: dict) -> list[dict]:
    """``body`` with the ladder's ``note`` after its ``pinned`` lead. A lead
    that holds an earlier compaction's summary takes the note into that
    message, so the transcript carries one summary."""
    idx = next((i for i in range(pinned) if _is_compaction_note(body[i])), None)
    if idx is None:
        return body[:pinned] + [note] + body[pinned:]
    earlier = body[idx]
    merged = {
        **earlier,
        "content": _msg_content_to_str(earlier)
        + "\n"
        + note["content"].removeprefix("[Compaction summary]\n"),
    }
    return body[:idx] + [merged] + body[idx + 1:]


def _compact_deterministic(
    *,
    head: list[dict],
    body: list[dict],
    tail_count: int,
    input_tokens: int,
    target_input_tokens: int,
    model: str,
    tools: list[dict] | None,
    site: str,
) -> tuple[list[dict], int, int]:
    """Run the ladder over ``head + body``, where the last ``tail_count``
    messages of ``body`` are the live tail and keep their bytes.

    Returns (messages, output_tokens, dropped_count). Raises
    ``CompactionInfeasible`` when what the ladder may not shed -- the head, the
    operator instruction, and the live tail -- exceeds the budget on its own.
    """
    reach = max(0, len(body) - tail_count)

    # Pin the leading user turns: the operator instruction, or an earlier
    # summary that carries it (the summarizer keeps it too).
    pinned = 0
    while pinned < len(body) and body[pinned].get("role") == "user":
        pinned += 1

    # The live tail by identity; steps 1-2 replace dicts only below ``reach``.
    live_tail_ids = {id(m) for m in body[reach:]}

    def _fits(candidate: list[dict]) -> int | None:
        """Token count of ``candidate`` when it is under budget, else None."""
        est = estimate_input_tokens(candidate, model=model, tools=tools)
        return est if est <= target_input_tokens else None

    # 1. Fold repeated identical tool results.
    body, folded = _fold_repeated_tool_results(body, reach)
    truncated = 0
    if folded:
        out = head + body
        est = _fits(out)
        if est is not None:
            return out, est, 0

    # 2. Truncate older row dumps, oldest first.
    for i in _truncatable_indices(body, reach):
        rewritten = _truncate_rows(_msg_content_to_str(body[i]), _KEEP_ROWS)
        if rewritten is None:
            continue
        body[i] = {**body[i], "content": rewritten}
        truncated += 1
        out = head + body
        est = _fits(out)
        if est is not None:
            return out, est, 0

    # 3. Drop the oldest unpinned message, and the results it orphans; stop
    #    before a drop that would take a live-tail message with it.
    dropped = 0
    while len(body) - pinned > tail_count:
        candidate = body[:pinned] + _trim_tail_to_closed_boundary(body[pinned + 1 :])
        if not live_tail_ids <= {id(m) for m in candidate}:
            break
        dropped += len(body) - len(candidate)
        body = candidate
        out = head + _with_note(
            body, pinned, _compaction_note(dropped, folded, truncated)
        )
        est = _fits(out)
        if est is not None:
            return out, est, dropped

    # 4. Only the pinned head and the live tail are left, and they do not fit.
    raise CompactionInfeasible(
        f"deterministic ladder exhausted at site={site}: head ({len(head)} "
        f"msgs) + instruction ({pinned} msgs) + live tail ({len(body) - pinned} "
        f"msgs) exceed target={target_input_tokens} "
        f"(input_tokens={input_tokens})"
    )


# ---------------------------------------------------------------------------
# Summarizer call
# ---------------------------------------------------------------------------


def _trim_middle_for_summarizer(
    middle: list[dict],
    *,
    model: str,
    summary_max_tokens: int,
    max_model_len: int,
    safety_margin: int,
) -> tuple[list[dict], int]:
    """Drop the oldest middle messages until the summarizer prompt plus
    ``summary_max_tokens`` fits ``max_model_len - safety_margin``. Returns
    (kept_middle, dropped_count)."""
    cap = max_model_len - summary_max_tokens - safety_margin
    if cap <= 0:
        return middle, 0
    kept = list(middle)
    dropped = 0
    while kept:
        user_text = _render_compact_user(kept)
        sm = [
            {"role": "system", "content": _COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        est = estimate_input_tokens(sm, model=model)
        if est <= cap:
            return kept, dropped
        kept = kept[1:]
        dropped += 1
    return kept, dropped


def _call_summarizer(
    *,
    middle: list[dict],
    model: str,
    vllm_url: str,
    api_key: str,
    summary_max_tokens: int,
    timeout: float,
    transport_subagent_id: str | None,
    safety_margin: int,
    cancel_event: threading.Event | None,
) -> str:
    """One summary call over ``middle`` with thinking off (module
    docstring). A middle too large for the served window loses its oldest
    messages first, and the excerpt says so."""
    kept_middle, dropped = _trim_middle_for_summarizer(
        middle,
        model=model,
        summary_max_tokens=summary_max_tokens,
        max_model_len=served_window(),
        safety_margin=safety_margin,
    )
    user_text = _render_compact_user(kept_middle)
    if dropped > 0:
        user_text = (
            f"[Truncated {dropped} earliest middle messages to fit "
            f"summarizer budget. Older context is gone — summarize what "
            f"remains faithfully.]\n\n" + user_text
        )
    summarizer_messages = [
        {"role": "system", "content": _COMPACT_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "model": model,
        "messages": summarizer_messages,
        **thinking_sampling_kwargs(temperature=1.0, reasoning_effort="none"),
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": summary_max_tokens,
        "transport_kind": "compactor",
    }
    if transport_subagent_id is not None:
        kwargs["transport_subagent_id"] = transport_subagent_id
    if cancel_event is not None:
        kwargs["cancel_event"] = cancel_event
    resp = chat_completions_raw(vllm_url, api_key, **kwargs)
    choice = resp.choices[0]
    text = choice.message.content or ""
    return _strip_thinking(text)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


_DEFAULT_BUDGETS: dict[str, int] = {
    "reasoner": 38000,
    "examiner": 38000,
}

_BUDGET_ENV_VARS: dict[str, str] = {
    "reasoner": "SEARCH_COMPACT_REASONER_BUDGET",
    "examiner": "SEARCH_COMPACT_EXAMINER_BUDGET",
}


def budget_for(role: str) -> int:
    """The compaction budget in input tokens of ``role`` (``"reasoner"`` or
    ``"examiner"``): its env var (``_BUDGET_ENV_VARS``) where set, else
    ``_DEFAULT_BUDGETS``. Config load refuses a value that is not an
    integer >= 1."""
    raw = os.environ.get(_BUDGET_ENV_VARS[role])
    return int(raw) if raw is not None else _DEFAULT_BUDGETS[role]


def refuse_budgets_past(found, roles) -> None:
    """Raise :class:`~worlds.llm.endpoint_spec.EndpointDiscoveryError` when
    the compaction budget of one of ``roles`` (the roles that run) exceeds
    the input budget of the discovered serve ``found``: a transcript held to
    it would never compact before the serve refused it with a 400 no retry
    clears."""
    from worlds.llm.endpoint_spec import EndpointDiscoveryError

    over = [f"{_BUDGET_ENV_VARS[role]}={budget_for(role)}"
            for role in roles if budget_for(role) > found.input_budget]
    if over:
        raise EndpointDiscoveryError(
            f"compaction budget {', '.join(over)} exceeds the serve's input budget "
            f"{found.input_budget} (window {found.max_model_len})")


def served_window() -> int:
    """The serve's context window, as endpoint discovery measured it; the
    summary prompt is trimmed to fit it. Raises when no spec is installed."""
    from worlds.llm.endpoint_spec import spec

    return int(spec().max_model_len)


def compact_transcript(
    messages: list[dict],
    *,
    target_input_tokens: int,
    model: str,
    vllm_url: str,
    api_key: str,
    tools: list[dict] | None = None,
    head_count: int = 1,
    tail_count: int = 6,
    summary_max_tokens: int = 2048,
    safety_margin_tokens: int = 1024,
    site: str = "unknown",
    transport_subagent_id: str | None = None,
    cancel_event: threading.Event | None = None,
) -> list[dict]:
    """``messages`` compacted to at most ``target_input_tokens`` (module
    docstring); below budget, ``messages`` itself.

    ``site`` names the call site in log lines; ``transport_subagent_id``
    groups the summary call in the flight log; setting ``cancel_event``
    aborts it. Raises :class:`CompactionInfeasible` when nothing fits and
    :class:`CompactionInvariantError` on a tool-protocol violation.
    """
    # 1. Cheap gate.
    if len(messages) <= _CHEAP_GATE_MSG_COUNT:
        return messages

    # 2. Token estimate.
    input_tokens = estimate_input_tokens(messages, model=model, tools=tools)

    # 3. Budget check.
    if input_tokens <= target_input_tokens:
        return messages

    # 4. Split.
    if len(messages) <= head_count + tail_count:
        raise CompactionInfeasible(
            f"messages length {len(messages)} <= head_count + tail_count "
            f"({head_count + tail_count}); nothing to compact (input_tokens="
            f"{input_tokens}, target={target_input_tokens})"
        )
    head = list(messages[:head_count])
    raw_tail = list(messages[-tail_count:])
    middle = list(messages[head_count : len(messages) - tail_count])
    if not middle:
        raise CompactionInfeasible(
            f"empty middle slice (head_count={head_count}, "
            f"tail_count={tail_count}, len={len(messages)})"
        )

    # 5. The ladder works from the untrimmed tail: the middle survives, so a
    #    tail result whose call sits in the middle is not an orphan.
    def _ladder(t0: float) -> list[dict]:
        out, output_tokens, dropped = _compact_deterministic(
            head=head,
            body=list(messages[head_count:]),
            tail_count=tail_count,
            input_tokens=input_tokens,
            target_input_tokens=target_input_tokens,
            model=model,
            tools=tools,
            site=site,
        )
        _validate_invariants(out)
        _log_fired(site, input_tokens, output_tokens, 0, dropped, len(raw_tail), time.time() - t0)
        return out

    # 5b. Tail trim to closed boundary.
    tail = _trim_tail_to_closed_boundary(raw_tail)

    # 6. LLM-summary call.
    t0 = time.time()
    summary_text = _call_summarizer(
        middle=middle,
        model=model,
        vllm_url=vllm_url,
        api_key=api_key,
        summary_max_tokens=summary_max_tokens,
        timeout=reasoner_timeout_s(),
        transport_subagent_id=transport_subagent_id,
        safety_margin=safety_margin_tokens,
        cancel_event=cancel_event,
    )
    latency = time.time() - t0
    if not summary_text.strip():
        log.warning("summarizer returned empty content (site=%s) in %.1f s; "
                    "the deterministic ladder compacts this one", site, latency)
        return _ladder(time.time())

    # 7. Assemble.
    summary_msg: dict = {
        "role": "user",
        "content": f"[Compaction summary]\n{summary_text}",
    }
    out: list[dict] = head + [summary_msg] + tail

    # 8. Re-estimate.
    output_tokens = estimate_input_tokens(out, model=model, tools=tools)
    if output_tokens > target_input_tokens:
        raise CompactionInfeasible(
            f"after summary, output_tokens={output_tokens} still exceeds "
            f"target={target_input_tokens} (site={site}, "
            f"input_tokens={input_tokens})"
        )

    # 9. Invariant validation.
    _validate_invariants(out)

    summary_only_tokens = estimate_input_tokens(
        [{"role": "user", "content": summary_msg["content"]}],
        model=model,
    )

    _log_fired(site, input_tokens, output_tokens, summary_only_tokens, len(middle), len(tail), latency)
    return out


__all__ = [
    "CompactionInfeasible",
    "CompactionInvariantError",
    "compact_transcript",
    "budget_for",
    "estimate_input_tokens",
    "served_window",
]
