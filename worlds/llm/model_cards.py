"""Client-side model card, keyed by the discovered served alias.

The paper's model's row: the HF tokenizer repo (prompt sizing and response
metering) and the thinking-mode sampling envelope. The serve-side half of a
model's facts (model path, parsers, TP, spec-decode composition) lives with
the serve — serve and client run on different boxes, so each layer carries
only the fields it consumes.

Resolution: exact served-alias match, else the Inkling card.
``presence_penalty: None`` means the card declares no penalty term and the
request carries no key.
"""

from __future__ import annotations

from typing import Any, TypedDict


class ModelCard(TypedDict):
    tokenizer: str
    top_p: float
    top_k: int
    presence_penalty: float | None


# Thinking Machines publishes no sampling recommendation for Inkling — no
# generation_config.json in the BF16 or the NVFP4 repo, nothing in the
# model card. This is a permissive envelope, not a card-derived one, and it
# declares no presence penalty.
#
# Response length is governed separately by the chat template's
# `reasoning_effort` request field ({none:0.0, minimal:0.1, low:0.2,
# medium:0.7, high:0.9, max:0.99}, or a raw float in [0.0, 0.99]), which
# DEFAULTS TO 0.9 when the request omits it — the expensive end.
_INKLING = ModelCard(
    tokenizer="thinkingmachines/Inkling-Small-NVFP4",
    top_p=0.95,
    top_k=64,
    presence_penalty=None,
)

CARDS: dict[str, ModelCard] = {
    "inkling-small": _INKLING,
}


def card_for(model_id: str | None) -> ModelCard:
    """The card for a served alias; the Inkling card as fallback."""
    return CARDS.get((model_id or "").strip().lower(), _INKLING)


def envelope_kwargs(model_id: str | None) -> dict[str, Any]:
    """The card's sampling fields as flat request kwargs (no temperature)."""
    card = card_for(model_id)
    kwargs: dict[str, Any] = {"top_p": card["top_p"], "top_k": card["top_k"]}
    if card["presence_penalty"] is not None:
        kwargs["presence_penalty"] = card["presence_penalty"]
    return kwargs
