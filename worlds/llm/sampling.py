"""Centralised sampling kwargs for reasoner thinking calls.

Every LLM call in the compiler runs in thinking mode: the model reasons
before it commits an answer, and the serve's reasoning parser routes that
span into ``message.reasoning_content``. Reasoner turns are native tool
calls (``tools`` + ``tool_choice="auto"``); structured steps send a strict
``json_schema``, which a serve must apply only after the reasoning
(``endpoint_spec.probe_reasoning`` refuses one that does not).

The envelope is ``worlds.llm.model_card.SAMPLING_ENVELOPE``.
"""

from __future__ import annotations

import os
from typing import Any

from worlds.llm.model_card import SAMPLING_ENVELOPE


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

    ``temperature`` is the caller's: ``1.0`` on every engine call. The
    envelope declares no presence penalty, so a request carries no
    ``presence_penalty`` key. Thinking mode is never overridable.

    ``SEARCH_SAMPLING_REASONING_EFFORT`` is the arm's reasoning effort:
    the run config's ``reasoning_effort``, exported when the config loads
    (a shell setting wins, which is how the effort sweep sets each rung).
    It is sent on every call, passed through VERBATIM as a top-level
    string. Unset raises: a request without the field rides the serve's own
    default (Inkling's template: 0.9), an effort no arm asked for and no
    manifest records, and this layer holds no default of its own for the
    same reason. The wire type is a STRING: SGLang 0.5.18 converts it
    before the chat template sees it
    (``serving_chat._parse_inkling_reasoning_effort``: ``"0.99"`` to 0.99,
    ``"none"`` to 0.0, over the range [0, 0.99]), and a serve that takes
    the field refuses a JSON float for it (``invalid type: floating point
    0.99, expected a string``), so the value is never parsed into a number
    here.

    ``reasoning_effort`` is one call's own rung over the arm's, in the same
    top-level field: a call that only reshapes an answer into a schema
    sends ``"none"``. ``None`` leaves the arm's rung.

    A serve that refuses the rung it was handed answers 400 on EVERY
    request of the arm, and a 4xx is the method's own request refused,
    never infra (``worlds.search.reasoning.errors.is_transient_infra``):
    every Reasoner would drop and every episode abort before flight, a
    scored zero. Discovery therefore sends the arm's rung once before any
    episode and refuses a serve that answers it 4xx
    (``endpoint_spec.probe_reasoning``).
    """
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        **SAMPLING_ENVELOPE,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    effort = reasoning_effort or os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if not effort:
        raise RuntimeError(
            "SEARCH_SAMPLING_REASONING_EFFORT is unset, so this call would ride the "
            "serve's default reasoning effort: load a run config (it declares "
            "`reasoning_effort`) or set the variable"
        )
    kwargs["reasoning_effort"] = effort
    return kwargs
