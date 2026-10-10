"""Sampling kwargs for thinking-mode calls, off the served model's card
(``model_card``).

Every engine call runs in thinking mode; structured steps send a strict
``json_schema`` that the serve must apply only after the reasoning
(``endpoint_spec.probe_reasoning`` refuses a serve that does not).
"""

from __future__ import annotations

import copy
import os
from typing import Any

from worlds.llm.model_card import ModelCard, card_for


def thinking_sampling_kwargs(
    *, temperature: float, reasoning_effort: str | None = None, card: ModelCard | None = None
) -> dict[str, Any]:
    """The sampling kwargs for a thinking-mode call, all flat top-level keys.

    Flat rather than under ``extra_body``: a hosted OpenAI-compatible
    endpoint drops an ``extra_body`` object, and both transports read flat.

    ``card`` is the installed spec's model's card unless given (discovery's
    probe runs before the spec is installed). The effort is
    ``reasoning_effort`` when given (a call that only reshapes an answer
    into a schema sends ``"none"``), else the arm's
    ``SEARCH_SAMPLING_REASONING_EFFORT`` (exported from the run config's
    ``reasoning_effort``; a shell setting wins). Unset raises rather than
    ride the serve's default, and so does an effort the card's template does
    not take. ``none`` sets the card's thinking-off fields; any other effort
    rides as ``reasoning_effort``, a string: SGLang 0.5.18 parses Inkling's
    (``"0.99"`` to 0.99, ``"none"`` to 0.0, range [0, 0.99]; ``"1.0"`` is
    answered 400). Discovery sends the arm's rung once and refuses a serve
    that answers it 4xx (``endpoint_spec.probe_reasoning``).
    """
    if card is None:
        from worlds.llm.endpoint_spec import spec

        card = card_for(spec().model_id)
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        **card.envelope,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    effort = reasoning_effort or os.environ.get("SEARCH_SAMPLING_REASONING_EFFORT", "").strip()
    if not effort:
        raise RuntimeError(
            "SEARCH_SAMPLING_REASONING_EFFORT is unset, so this call would ride the "
            "serve's default reasoning effort: load a run config (it declares "
            "`reasoning_effort`) or set the variable"
        )
    if not card.takes(effort):
        raise ValueError(
            f"reasoning_effort={effort} is not one {card.tokenizer}'s chat template takes "
            f"({'|'.join(card.efforts)}, or none for thinking off): set the config's reasoning_effort (or "
            f"SEARCH_SAMPLING_REASONING_EFFORT) to one it takes"
        )
    if effort == "none":
        kwargs.update(copy.deepcopy(card.thinking_off))
    else:
        kwargs["reasoning_effort"] = effort
    return kwargs
