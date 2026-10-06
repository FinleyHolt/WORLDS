"""Centralised sampling kwargs for reasoner thinking calls.

Every LLM call in the compiler runs in thinking mode: the model reasons
before it commits a structured answer, and the serve's reasoning parser
routes that span into ``message.reasoning_content``. Reasoner turns are
native tool calls (``tools`` + ``tool_choice="auto"``, per-tool
``strict: true``); the thinking span stays unconstrained either way.

The envelope is Inkling's thinking-mode set (``worlds.llm.model_card``).
"""

from __future__ import annotations

import os
from typing import Any

from worlds.llm.model_card import SAMPLING_ENVELOPE


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def thinking_sampling_kwargs(
    *, temperature: float, reasoning_effort: str | None = None
) -> dict[str, Any]:
    """Build the sampling sub-kwargs for a thinking-mode call.

    Every field is a flat top-level request key. Callers merge this into
    their request kwargs alongside ``model``, ``messages``, ``tools``,
    ``tool_choice``, ``response_format``, ``transport_kind``, etc.

    ``top_k`` and ``chat_template_kwargs`` ride at the top level rather
    than nested under ``extra_body``. A self-hosted serve may read them either way; a
    hosted OpenAI-compatible endpoint reads only the flat form and
    silently drops an ``extra_body`` object, which would take them with
    it. Flat is the shape both transports honour.

    ``temperature``:
      - reasoner turns use ``1.0`` (model card creative default).
      - a lower value (e.g. ``0.6``, the model card precise default)
        suits a more deterministic, less exploratory commit.

    ``SEARCH_SAMPLING_TEMPERATURE`` / ``SEARCH_SAMPLING_PRESENCE_PENALTY``
    override the corresponding field for envelope-sweep measurement runs
    (a sweep sets them per cell; unset — the deployed default — leaves the
    envelope exactly as the card declares, including carrying NO
    presence_penalty key, since the card declares no penalty term).
    Thinking mode is never overridable.

    ``SEARCH_SAMPLING_REASONING_EFFORT`` is the arm's reasoning effort:
    the run config's ``reasoning_effort``, exported when the config loads
    (a shell setting wins, which is how the effort sweep sets each rung).
    It is sent on every call, passed through VERBATIM as a top-level
    string. Unset raises: a request without the field rides the serve's own
    default (Inkling's template: 0.9), an effort no arm asked for and no
    manifest records, and this layer holds no default of its own for the
    same reason. What a card accepts is the card's business — a named rung
    (``high``) or a raw float spelled as a string (``0.99``) — and the wire
    type is a STRING either way: a serve that takes the field refuses a
    JSON float for it (``invalid type: floating point 0.99, expected a
    string``), so the value is never parsed into a number here.

    ``reasoning_effort`` is one call's own rung over the arm's, in the same
    top-level field: a call that only reshapes an answer into a schema
    sends ``"none"``. ``None`` leaves the arm's rung.

    A serve whose template has no such field, or that refuses the rung it
    was handed, answers 400 on EVERY request of the arm. What that costs
    is worth stating plainly, because it is deterministic in the request
    and the loop above cannot tell: ``llm.http`` logs the response body
    and a request summary naming the field and its value, then raises. A
    4xx is the method's own request refused, never infra
    (``worlds.search.reasoning.errors.is_transient_infra``): Interpret
    drops each Reasoner on its first refused call, and a Reasoner stage
    that retries ``errors.RETRIABLE_LLM_ERRORS`` (Ground, Ask, the stop
    round) re-sends the same bytes to its cap before it gives up. With
    every Reasoner dropped, the compile keeps no plan and the episode
    aborts before flight, a scored zero. So a misspelled effort costs the
    arm every episode, and the ONE place that says why is the request
    summary in the log.
    """
    temp_override = _env_float("SEARCH_SAMPLING_TEMPERATURE")
    pp_override = _env_float("SEARCH_SAMPLING_PRESENCE_PENALTY")
    kwargs: dict[str, Any] = {
        "temperature": temperature if temp_override is None else temp_override,
        **SAMPLING_ENVELOPE,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if pp_override is not None:
        kwargs["presence_penalty"] = pp_override
    effort = reasoning_effort or os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if not effort:
        raise RuntimeError(
            "SEARCH_SAMPLING_REASONING_EFFORT is unset, so this call would ride the "
            "serve's default reasoning effort: load a run config (it declares "
            "`reasoning_effort`) or set the variable"
        )
    kwargs["reasoning_effort"] = effort
    return kwargs
