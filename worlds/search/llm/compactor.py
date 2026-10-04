"""Autocompact for the parse-first reasoning engine, in two modes.

When the assembled prompt for any LLM call site (reasoner, critic, grader,
concept-union, subagents, examiner) would exceed the call site's
token budget, ``compact_transcript`` returns a shortened message list whose
token count fits the budget. ``SEARCH_COMPACT_MODE`` picks how:

``summarize`` (the default, and the release's method)
    One LLM-summary call against the same Qwen3.6 endpoint over the middle of
    the transcript, assembling ``[head, summary, tail]``.

``deterministic``
    The same transcript shape reached without calling the model at all, by a
    ladder that sheds re-derivable text cheapest-first and re-estimates after
    each step:

      1. Fold every superseded byte-identical tool result to a one-line
         pointer at the copy that survives. The tools are read-only views over
         one world-state graph, so a repeat call returns the same bytes and
         only the newest copy carries information.
      2. Truncate older ``search_features`` / ``get_feature_context`` results
         to their first rows, each keeping a one-line census of what it
         dropped. The rows are ranked, so the front of the list is the part
         the reasoner acted on.
      3. Drop the oldest tool-call/result pairs whole, oldest first, leaving a
         synthetic ``[Compaction summary]`` user message that counts what the
         first three steps did. The operator instruction is pinned beside the
         head, and a drop that would take a live-tail message with it is
         refused rather than made.
      4. Raise ``CompactionInfeasible``: the head, the instruction and the
         live tail exceed the budget on their own, and no step above may
         touch them.

    Steps 1 and 2 rewrite content bytes in place -- message count, order and
    roles are invariant -- so only step 3 can move the tool protocol, and it
    drops through ``_trim_tail_to_closed_boundary``. The stubs and census
    lines are deterministic bytes, so a second fire over the same transcript
    writes the same prompt.

An arm switching mode changes what the reasoner reads, never what it is asked:
the summariser's own call is the only LLM call either mode makes, and
``deterministic`` makes none.

The summarizer call uses the Qwen3.6-35B-A3B sampling defaults the
rest of the pipeline uses (``temperature=1.0``, ``top_p=0.95``,
``presence_penalty=1.5``, ``top_k=20``), pins ``min_p`` to ``0.0``, and
turns thinking off because
compression is not a reasoning task: with thinking on, the model can spend
the entire ``max_tokens`` budget inside its reasoning channel and return
``content=""``. Two families say this two ways and a serve reads only its
own, so the call carries both -- ``chat_template_kwargs.enable_thinking=False``
for Qwen's template, ``reasoning_effort="none"`` for Inkling's, whose
template never reads the former. Both ride flat at the top level of the
request body, the one shape every serve reads. No determinism is imposed;
runs vary turn-to-turn the same way the rest of the pipeline does.

A summarizer that answers with nothing anyway does not end the call: the
``deterministic`` ladder below compacts that one transcript instead, and the
run log says it happened. Only the ladder's own step 4 is fatal, because
that one is a real infeasibility rather than a serve returning an empty
string -- an empty summary broke every reasoner holding the transcript.

Below-budget calls return the input list unchanged (identity, same
``id()``), preserving byte-identical APC across the N parallel
reasoner fanouts. Above-budget calls split ``messages`` into head
(system) + middle + tail, drop tool-protocol orphans from the tail,
issue one summary call against the middle, and assemble
``[head, synthetic_summary_user_msg, *trimmed_tail]``. The post-call
sweep validates ``tool_call_id`` closure; ``CompactionInvariantError``
is raised if it fails. ``CompactionInfeasible`` is raised if no
strategy can bring the prompt under budget; better to fail loudly
than POST a request that will 400.

Environment overrides (read at call time):

  ``SEARCH_COMPACT_ENABLE``              "1" / "0"; global on/off (default on)
  ``SEARCH_COMPACT_MODE``                "summarize" / "deterministic"
                                         (default "summarize")
  ``SEARCH_COMPACT_TOKENIZER_NAME``      HF tokenizer name (default mapped from
                                         the model alias; falls back to
                                         "Qwen/Qwen3.6-35B-A3B")

Per-stage budget env vars (consumed by callers, not this module):

  ``SEARCH_COMPACT_STAGE1_BUDGET``
  ``SEARCH_COMPACT_STAGE2_3_BUDGET``
  ``SEARCH_COMPACT_CRITIC_BUDGET``
  ``SEARCH_COMPACT_GRADER_BUDGET``
  ``SEARCH_COMPACT_CONCEPT_UNION_BUDGET``
  ``SEARCH_COMPACT_SUBAGENT_BUDGET``
  ``SEARCH_COMPACT_VERIFIER_BUDGET``
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from worlds.llm.http import _chat_completions_raw
from worlds.llm.tokenizer import _tokenizer

log = logging.getLogger(__name__)


# Default minimum messages required before compaction is even attempted.
# Below this, identity passthrough is unconditional. Avoids tokenizer load
# on the small grader-6a / stage-1 first-call paths.
_CHEAP_GATE_MSG_COUNT = 4


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


_COMPACT_SYSTEM_PROMPT = """\
You are a transcript compactor for a drone-search reasoner-resolution agent.
You will receive an excerpt of an in-progress conversation between a reasoner
agent (resolving a natural-language search target into a render spec), a
critic critic, and tool results. Your job is to produce a faithful, dense
summary so the conversation can continue with the older turns dropped.

Preserve, in priority order:
  1. Every resolved feature_id binding the reasoner has surfaced (id + the
     short label/category from the tool result), as a bulleted list.
  2. The reasoner's current plan, current stage, and the most recent critic
     verdict (advance / critique-with-revision / hold).
  3. The most recent tool calls and their results (tool name + canonicalized
     args + result summary), one bullet each.
  4. Any partial render-spec drafts the reasoner has emitted.
  5. Constraints inferred from the user's instruction or earlier critiques
     that bound the still-open question.

Do not invent. Do not fabricate feature_ids. If a binding is uncertain in the
source, mark it [uncertain] in the output. Output plain text under 1200 words,
structured as bulleted sections with the headings: "Resolved bindings",
"Plan and stage", "Latest verdict", "Tool history", "Partial spec",
"Constraints".
"""


# ---------------------------------------------------------------------------
# Errors and event record
# ---------------------------------------------------------------------------


class CompactionError(RuntimeError):
    """Base class for autocompact failures."""


class CompactionInfeasible(CompactionError):
    """No strategy can bring the prompt under target_input_tokens."""


class CompactionInvariantError(CompactionError):
    """Post-compaction sweep found an orphan tool_call_id or a duplicate
    synthetic summary message."""


@dataclass(frozen=True)
class CompactionEvent:
    """One compaction event for logging / dashboards."""

    site: str
    fired: bool
    input_tokens: int
    output_tokens: int
    summary_tokens: int
    middle_msg_count: int
    tail_msg_count: int
    latency_s: float

    def to_log_line(self) -> str:
        if not self.fired:
            return (
                f"[compactor] passthrough site={self.site} "
                f"input_tokens={self.input_tokens}"
            )
        return (
            f"[compactor] fired site={self.site} "
            f"input_tokens={self.input_tokens} output_tokens={self.output_tokens} "
            f"summary_tokens={self.summary_tokens} "
            f"middle_msgs={self.middle_msg_count} tail_msgs={self.tail_msg_count} "
            f"latency_s={self.latency_s:.2f}"
        )


def _messages_for_tokenization(messages: list[dict]) -> list[dict]:
    """Return a copy of ``messages`` with tool_calls.function.arguments
    parsed to a dict.

    OpenAI / vLLM send ``arguments`` as a JSON string on the wire; the
    Qwen3 chat template's ``tool_call.arguments | items`` filter expects
    a dict and raises ``TypeError: Can only get item pairs from a
    mapping`` on raw strings. vLLM's server-side templating parses the
    string before rendering; the local HF tokenizer does not. We mirror
    that fix-up here for token estimation only; the original messages
    list is unchanged and still flows out to vLLM with arguments as
    strings.
    """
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


def _estimate_input_tokens(
    messages: list[dict],
    *,
    model: str,
    tools: list[dict] | None = None,
) -> int | None:
    """Estimate the chat-templated input-token count vLLM will see.

    Uses ``tokenizer.apply_chat_template(... add_generation_prompt=True,
    tokenize=True)`` so the count matches the production token sequence.
    Tool-call ``arguments`` are pre-parsed to dicts (see
    ``_messages_for_tokenization``) because the Qwen3 chat template
    expects a mapping there, not a JSON string. Some tokenizer.json
    bundles do not accept the ``tools`` kwarg; we fall back to omitting
    it in that case.

    Returns ``None`` when the tokenizer cannot be loaded (offline run,
    unknown model alias) or when the chat template still raises after
    the args fix-up. Callers treat ``None`` as "cannot estimate, skip
    compaction".
    """
    tok = _tokenizer(model)
    if tok is None:
        return None
    prepared = _messages_for_tokenization(messages)
    try:
        text = tok.apply_chat_template(
            prepared,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
    except (TypeError, ValueError):
        try:
            text = tok.apply_chat_template(
                prepared,
                add_generation_prompt=True,
                tokenize=False,
            )
        except (TypeError, ValueError) as exc:
            log.warning(
                "compactor chat-template render failed: %s; skipping compaction",
                exc,
            )
            return None
    if not isinstance(text, str):
        # The chat-template render can return a list of strings when
        # multiple inputs are queued; we always pass one conversation,
        # so join back to a single string.
        text = "".join(text)
    ids = tok.encode(text, add_special_tokens=False)
    return len(ids)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _strip_thinking(text: str) -> str:
    """Drop any `<think>...</think>` block from ``text``.

    vLLM's qwen3 reasoning parser already extracts thinking into
    ``message.reasoning``, so production responses arrive with
    ``content`` already stripped. This guard catches replay fixtures and
    older vLLM builds where the parser is not enabled.
    """
    return _THINK_BLOCK_RE.sub("", text).strip()


def _msg_content_to_str(msg: dict) -> str:
    """Return a string representation of ``msg["content"]``.

    OpenAI multimodal messages carry list-of-parts content; tool results
    can be dicts; assistant messages can have ``content=None`` when
    ``tool_calls`` is populated.
    """
    c = msg.get("content")
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return json.dumps(c, default=str)


def _trim_tail_to_closed_boundary(raw_tail: list[dict]) -> list[dict]:
    """Drop tool-protocol orphans from the leading/middle of ``raw_tail``.

    Two passes:

    1. Drop any ``role:"assistant"`` turn whose ``tool_calls[*].id`` set is
       not a subset of the tool-result ids present in ``raw_tail``. The
       LLM cannot see assistant turns whose results are gone; those
       turns must be summarized away with the middle.
    2. Drop any ``role:"tool"`` whose ``tool_call_id`` is not produced by
       a kept assistant turn earlier in the result.

    Other roles (system, user) pass through unconditionally. Returns a
    new list; never mutates input.
    """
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
            # else: orphan tool message, drop
        else:
            out.append(m)
    return out


def _render_compact_user(middle: list[dict]) -> str:
    """Flatten ``middle`` to a plain-text excerpt for the summarizer.

    Verbatim string content per message; tool-call args printed
    raw (already JSON strings from the OpenAI/vLLM contract). No
    re-serialization of message dicts.
    """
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
    """Sweep ``messages`` for tool-protocol violations.

    Every ``role:"tool"`` must reference a ``tool_call_id`` produced by an
    earlier assistant message. No two consecutive synthetic
    ``[Compaction summary]`` user messages.
    """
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
        # system or other -- pass through
        last_was_compact_summary = False


# ---------------------------------------------------------------------------
# Deterministic ladder (SEARCH_COMPACT_MODE=deterministic)
# ---------------------------------------------------------------------------


#: Rows kept when an older tool result is truncated. The tools return ranked
#: rows, so the front of the list is what the reasoner acted on; five is one
#: screen of candidates, enough to keep a binding readable and small enough
#: that a dense-scene dump loses most of its bytes.
_KEEP_ROWS = 5

#: The tools whose results are row lists and therefore truncatable. Both are
#: read-only views over the world-state graph, so what a truncation drops is
#: re-derivable by calling the tool again.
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
    """Return ``node`` with every list longer than ``keep`` cut to its front.

    Walks dicts to any depth because the bulk of a tool result sits one level
    down: ``get_feature_context`` returns ``relations`` as a dict of buckets
    (``worlds/search/llm/tools.py:2484``), not as a list, and a top-level-only
    cut reaches none of it. List ITEMS are never walked -- a row keeps every
    field it has, or the truncation would change what a kept row says.
    Appends ``(path, kept, total)`` per cut so the caller can say what went.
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
    """Cut every row list in ``content`` to its first ``keep`` rows.

    ``search_features`` serialises a list of rows; ``get_feature_context`` a
    dict whose relation buckets are lists one level down. Returns the
    rewritten JSON plus a one-line census, or ``None`` when the result carries
    nothing to cut, is not the tool's JSON at all, or when the rewrite would
    be LONGER than what it replaces.

    The length guard is not defensive tidying: tool results arrive already
    serialised compact (``tools.py`` dumps with ``separators=(",", ":")``), so
    re-serialising recovers no bytes and the census line is pure addition. A
    result whose dropped rows are small -- short ints, escaped unicode --
    grows under truncation, and a ladder that commits a growing rewrite walks
    the whole transcript making the prompt bigger before it starts dropping.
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
            + ". Every tool here is a read-only view over the same world "
            "state: call one again to recover what a line above dropped."
        ),
    }


def _is_compaction_note(msg: dict) -> bool:
    return msg.get("role") == "user" and _msg_content_to_str(msg).startswith(
        "[Compaction summary]"
    )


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

    # The operator instruction is PINNED. ``head_count=1`` at every call site
    # leaves the head as the system message alone, so the leading user turn --
    # the mission -- is the first thing an oldest-first drop would take, and
    # the summarize arm keeps it as prose inside the summary. Dropping it here
    # would make the two modes answer different questions.
    pinned = 0
    while (
        pinned < len(body)
        and body[pinned].get("role") == "user"
        and not _is_compaction_note(body[pinned])
    ):
        pinned += 1

    # The live tail by identity. Steps 1 and 2 replace message dicts only
    # below ``reach``, so these objects survive them; step 3 must not take one
    # as collateral when it drops the assistant turn they answer.
    live_tail_ids = {id(m) for m in body[reach:]}

    def _fits(candidate: list[dict]) -> int | None:
        """Token count of ``candidate`` when it is under budget, else None."""
        est = _estimate_input_tokens(candidate, model=model, tools=tools)
        if est is None:
            raise CompactionInfeasible(
                f"the prompt stopped being measurable mid-ladder (site={site}, "
                f"input_tokens={input_tokens}): returning an unmeasured prompt "
                "against a served window is the overflow this exists to avoid"
            )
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

    # 3. Drop the oldest tool-call/result pairs whole. Dropping the oldest
    #    unpinned message orphans its results; the boundary trimmer sweeps
    #    them, which is what makes the drop a pair drop. A drop that would
    #    take a live-tail message with it -- an assistant whose parallel tool
    #    calls are answered across the boundary -- is refused instead: past
    #    that point there is nothing left to shed but the live view.
    dropped = 0
    while len(body) - pinned > tail_count:
        candidate = body[:pinned] + _trim_tail_to_closed_boundary(body[pinned + 1 :])
        if not live_tail_ids <= {id(m) for m in candidate}:
            break
        dropped += len(body) - len(candidate)
        body = candidate
        out = (
            head
            + body[:pinned]
            + [_compaction_note(dropped, folded, truncated)]
            + body[pinned:]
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
    """Drop oldest middle messages until the summarizer call fits.

    The summarizer prompt is ``[system, user(rendered_middle)]``; its
    chat-templated input plus ``summary_max_tokens`` must not exceed
    ``max_model_len - safety_margin``. Renders the middle, tokenizes,
    drops oldest messages one at a time when over budget, and re-renders.
    Returns (kept_middle, dropped_count).
    """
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
        est = _estimate_input_tokens(sm, model=model)
        if est is None or est <= cap:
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
    max_model_len: int,
    safety_margin: int,
) -> str:
    """Issue one chat-completions call to summarize ``middle``.

    Uses the Qwen3.6-35B-A3B "thinking" sampling defaults that the
    reasoner/critic agents already use; the response is plain text,
    ``<think>...</think>`` blocks are stripped defensively. If
    ``middle`` is so large that the summarizer call would itself exceed
    ``max_model_len``, oldest middle messages are dropped until it
    fits; a ``[Truncated N earliest messages]`` line is prepended to
    the user text so the model knows the excerpt is not exhaustive.
    """
    kept_middle, dropped = _trim_middle_for_summarizer(
        middle,
        model=model,
        summary_max_tokens=summary_max_tokens,
        max_model_len=max_model_len,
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
    # Summarization is a compression task; disable
    # thinking so the full ``max_tokens`` budget produces output content.
    # With thinking on, the model can spend all of ``max_tokens`` inside
    # <think>...</think> and return ``content=""``, which forces a
    # CompactionInfeasible.
    #
    # TWO FAMILIES SAY THIS TWO WAYS, and the call carries both because a
    # serve reads one and ignores the other. Qwen's template reads
    # ``enable_thinking``; Inkling's never does, and its dial is the
    # OpenAI ``reasoning_effort`` field, whose ``none`` rung is 0.0.
    # Measured against Inkling-Small on a 900-turn transcript: as sent
    # with ``enable_thinking`` alone, one call in three finished on
    # ``length`` with 7,327 characters of reasoning and an empty content;
    # with the rung, three of three returned a summary, 0 characters of
    # reasoning, in 0.5 s against 4 to 10 s.
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "model": model,
        "messages": summarizer_messages,
        "temperature": 1.0,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "max_tokens": summary_max_tokens,
        "top_k": 20,
        "min_p": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "transport_kind": "compactor",
    }
    if transport_subagent_id is not None:
        kwargs["transport_subagent_id"] = transport_subagent_id
    resp = _chat_completions_raw(vllm_url, api_key, **kwargs)
    choice = resp.choices[0]
    text = choice.message.content or ""
    return _strip_thinking(text)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _enabled() -> bool:
    raw = os.environ.get("SEARCH_COMPACT_ENABLE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_MODES = ("summarize", "deterministic")


def _mode() -> str:
    """Which ladder ``compact_transcript`` runs. Read at call time.

    A misspelled mode RAISES rather than falling back to the default: an arm
    that silently ran the control is an arm whose number is quoted as the
    arm's. The value rides the manifest under ``SEARCH_COMPACT_``.
    """
    raw = os.environ.get("SEARCH_COMPACT_MODE", "summarize").strip().lower()
    if raw not in _MODES:
        raise CompactionError(
            f"SEARCH_COMPACT_MODE={raw!r} is not one of {list(_MODES)}"
        )
    return raw


# Per-role default budgets and matching env-var overrides. Callers pass a
# role string (e.g. "stage2_3") to ``budget_for`` and get an int. The
# launcher / compiler can either set the env vars or call ``budget_for``
# directly when assembling kwargs for the agents.

_DEFAULT_BUDGETS: dict[str, int] = {
    "stage1": 8000,
    "stage2_3": 38000,
    "critic": 38000,
    "grader": 38000,
    "concept_union": 20000,
    "subagent": 20000,
    "examiner": 8000,
}

_BUDGET_ENV_VARS: dict[str, str] = {
    "stage1": "SEARCH_COMPACT_STAGE1_BUDGET",
    "stage2_3": "SEARCH_COMPACT_STAGE2_3_BUDGET",
    "critic": "SEARCH_COMPACT_CRITIC_BUDGET",
    "grader": "SEARCH_COMPACT_GRADER_BUDGET",
    "concept_union": "SEARCH_COMPACT_CONCEPT_UNION_BUDGET",
    "subagent": "SEARCH_COMPACT_SUBAGENT_BUDGET",
    "examiner": "SEARCH_COMPACT_VERIFIER_BUDGET",
}


def budget_for(role: str, *, override: int | None = None) -> int:
    """Return the per-role compaction budget in input tokens.

    Resolution order: ``override`` > env var (``_BUDGET_ENV_VARS[role]``)
    > the default in ``_DEFAULT_BUDGETS``. Unknown ``role`` strings fall
    back to the ``stage2_3`` default (the safest large budget) with a
    one-line warning.
    """
    if override is not None:
        return int(override)
    env_var = _BUDGET_ENV_VARS.get(role)
    if env_var:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            try:
                return int(raw)
            except ValueError:
                log.warning("ignoring non-integer %s=%r; using default", env_var, raw)
    if role not in _DEFAULT_BUDGETS:
        log.warning("unknown compactor role %r; falling back to stage2_3 default", role)
        return _DEFAULT_BUDGETS["stage2_3"]
    return _DEFAULT_BUDGETS[role]


# The reference Qwen3.6-35B-A3B deployment runs ``--max-model-len 65536``.
# The summarizer call is itself a chat
# completion against that server, so its trim cap must be sized against
# the *real* window, not a larger nominal one: a summarizer prompt that
# fits a 131072 budget but exceeds 65536 is rejected with a hard 400 the
# retry loop cannot clear (the input is identical every attempt), and the
# reasoner loses its round. One knob, env-overridable so it tracks the
# server's ``--max-model-len`` if that ever changes.
_DEPLOYED_MAX_MODEL_LEN = 65536


def _resolve_max_model_len(explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    raw = os.environ.get("SEARCH_COMPACT_MAX_MODEL_LEN", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            log.warning(
                "ignoring non-integer SEARCH_COMPACT_MAX_MODEL_LEN=%r; using %d",
                raw,
                _DEPLOYED_MAX_MODEL_LEN,
            )
    return _DEPLOYED_MAX_MODEL_LEN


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
    summarizer_timeout: float = 240.0,
    max_model_len: int | None = None,
    safety_margin_tokens: int = 1024,
    site: str = "unknown",
    transport_subagent_id: str | None = None,
    log_fn: Callable[[CompactionEvent], None] | None = None,
) -> list[dict]:
    """Return a possibly-compacted view of ``messages`` whose
    chat-templated input-token count is <= ``target_input_tokens``.

    Below budget: returns ``messages`` unchanged (identity, same
    ``id()``), in either mode. Above budget under the default
    ``SEARCH_COMPACT_MODE=summarize``: issues one LLM-summary call against
    ``vllm_url`` and returns
    ``[*head, synthetic_summary_user_msg, *trimmed_tail]``. Above budget under
    ``deterministic``: runs the ladder in ``_compact_deterministic`` and makes
    no LLM call, so ``vllm_url`` and ``api_key`` go unused.

    ``site`` identifies the call site for log lines (e.g.
    ``"reasoner.step_tools"``). ``transport_subagent_id`` is plumbed
    into the summarizer's flight log so the dashboard can group its
    calls per reasoner.

    Raises ``CompactionInfeasible`` if the summary itself does not fit
    or if the middle slice is empty (transcript too small to compact
    further). Raises ``CompactionInvariantError`` if the post-call
    sweep finds a tool-protocol violation.
    """
    if not _enabled():
        return messages

    max_model_len = _resolve_max_model_len(max_model_len)

    # 1. Cheap gate.
    if len(messages) <= _CHEAP_GATE_MSG_COUNT:
        return messages

    # 2. Token estimate.
    input_tokens = _estimate_input_tokens(messages, model=model, tools=tools)
    if input_tokens is None:
        # Tokenizer unavailable (offline run, unknown model alias). Skip
        # compaction; identity passthrough preserves prior behaviour.
        return messages

    # 3. Budget check.
    if input_tokens <= target_input_tokens:
        if log_fn is not None:
            log_fn(
                CompactionEvent(
                    site=site,
                    fired=False,
                    input_tokens=input_tokens,
                    output_tokens=input_tokens,
                    summary_tokens=0,
                    middle_msg_count=0,
                    tail_msg_count=0,
                    latency_s=0.0,
                )
            )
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

    # 5. The deterministic ladder: same split, same invariants, no LLM call.
    #    It keeps the live tail's bytes, so it works from the untrimmed
    #    ``raw_tail`` -- the middle survives, so a tool result whose assistant
    #    turn sits in the middle is not an orphan. Two callers: the mode, and
    #    the summarize path when the summarizer answers with nothing.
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
        event = CompactionEvent(
            site=site,
            fired=True,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            summary_tokens=0,
            middle_msg_count=dropped,
            tail_msg_count=len(raw_tail),
            latency_s=time.time() - t0,
        )
        if log_fn is not None:
            log_fn(event)
        else:
            log.info("%s", event.to_log_line())
        return out

    if _mode() == "deterministic":
        return _ladder(time.time())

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
        timeout=summarizer_timeout,
        transport_subagent_id=transport_subagent_id,
        max_model_len=max_model_len,
        safety_margin=safety_margin_tokens,
    )
    latency = time.time() - t0
    if not summary_text.strip():
        # A summarizer that answers with nothing must not take the reasoner
        # with it. The ladder sheds the same tokens with no model call, and it
        # raises on its own when the head, the instruction and the live tail
        # do not fit -- which is a real infeasibility rather than a serve
        # returning an empty string. Loud: a serve doing this on every call is
        # a serve to fix, and the run log has to say so.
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
    output_tokens = _estimate_input_tokens(out, model=model, tools=tools)
    if output_tokens is None:
        # Tokenizer dropped between calls (extremely unlikely). Trust the
        # summary call and skip the re-estimate; the post-call invariant
        # sweep will still catch tool-protocol violations.
        output_tokens = -1
    elif output_tokens > target_input_tokens:
        raise CompactionInfeasible(
            f"after summary, output_tokens={output_tokens} still exceeds "
            f"target={target_input_tokens} (site={site}, "
            f"input_tokens={input_tokens})"
        )

    # 9. Invariant validation.
    _validate_invariants(out)

    # Token count of the summary string alone, for logging.
    summary_only_tokens = _estimate_input_tokens(
        [{"role": "user", "content": summary_msg["content"]}],
        model=model,
    )
    if summary_only_tokens is None:
        summary_only_tokens = -1

    if log_fn is not None:
        log_fn(
            CompactionEvent(
                site=site,
                fired=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                summary_tokens=summary_only_tokens,
                middle_msg_count=len(middle),
                tail_msg_count=len(tail),
                latency_s=latency,
            )
        )
    else:
        log.info(
            "[compactor] fired site=%s input_tokens=%d output_tokens=%d "
            "summary_tokens=%d middle_msgs=%d tail_msgs=%d latency_s=%.2f",
            site,
            input_tokens,
            output_tokens,
            summary_only_tokens,
            len(middle),
            len(tail),
            latency,
        )
    return out


__all__ = [
    "CompactionError",
    "CompactionInfeasible",
    "CompactionInvariantError",
    "CompactionEvent",
    "compact_transcript",
    "budget_for",
]
