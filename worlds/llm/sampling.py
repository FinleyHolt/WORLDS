"""Sampling kwargs for thinking-mode calls (envelope in ``model_card``).

Every engine call runs in thinking mode; structured steps send a strict
``json_schema`` that the serve must apply only after the reasoning
(``endpoint_spec.probe_reasoning`` refuses a serve that does not).
"""

from __future__ import annotations

import os
from typing import Any

from worlds.llm.model_card import SAMPLING_ENVELOPE


def thinking_sampling_kwargs(
    *, temperature: float, reasoning_effort: str | None = None
) -> dict[str, Any]:
    """The sampling kwargs for a thinking-mode call, all flat top-level keys.

    Flat rather than under ``extra_body``: a hosted OpenAI-compatible
    endpoint drops an ``extra_body`` object, and both transports read flat.

    The effort is ``reasoning_effort`` when given (a call that only reshapes
    an answer into a schema sends ``"none"``), else the arm's
    ``SEARCH_SAMPLING_REASONING_EFFORT`` (exported from the run config's
    ``reasoning_effort``; a shell setting wins). Unset raises rather than
    ride the serve's default of 0.9. The value stays a string: SGLang
    0.5.18 parses it (``"0.99"`` to 0.99, ``"none"`` to 0.0, range
    [0, 0.99]; ``"1.0"`` is answered 400). Discovery sends the arm's rung once
    and refuses a serve that answers it 4xx (``endpoint_spec.probe_reasoning``).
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
