"""The client's half of each served model's card, keyed by the id
``GET /v1/models`` reports: its tokenizer, its sampling envelope (every
thinking-mode call samples under it), the reasoning efforts its chat
template takes, and the request fields that turn its thinking off.
Discovery refuses a served id with no card.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCard:
    #: The HF tokenizer repo behind the served id.
    tokenizer: str
    #: Sampling kwargs every thinking-mode call carries, besides temperature.
    envelope: dict[str, float | int]
    #: The ``reasoning_effort`` values the template takes with thinking on;
    #: ``None`` leaves the effort to the serve (discovery sends the arm's).
    efforts: tuple[str, ...] | None
    #: The thinking-on effort discovery's probe sends, whatever the arm's.
    probe_effort: str
    #: The fields an effort of ``none`` sets over the thinking-on ones.
    thinking_off: dict

    def takes(self, effort: str) -> bool:
        """Whether the card admits ``effort`` (``none`` turns thinking off)."""
        return self.efforts is None or effort == "none" or effort in self.efforts


# Inkling ships no sampling recommendation (no generation_config.json), so
# this envelope is a permissive choice; it carries no presence penalty.
# Response length is set by the chat template's `reasoning_effort` field
# (a number in [0, 0.99] or a named rung, which the run config checks and
# the serve parses), 0.9 when omitted; at `none` the model does not think.
INKLING = ModelCard(
    tokenizer="thinkingmachines/Inkling-Small-NVFP4",
    envelope={"top_p": 0.95, "top_k": 64},
    efforts=None,
    probe_effort="0.99",
    thinking_off={"reasoning_effort": "none"},
)

# Qwen3.8-Flash-Next: the envelope is the publisher's generation_config.json
# (RadixArk/Qwen3.8-Flash-Next-NVFP4: temperature 1.0, top_p 0.95, top_k 20,
# no other term; temperature is the caller's). Its chat_template.jinja takes
# reasoning_effort xhigh (its default), medium or low with thinking on and
# raises on any other value; with enable_thinking false it opens an empty
# think block and reads no effort, so thinking off sends none.
QWEN38_FLASH_NEXT = ModelCard(
    tokenizer="RadixArk/Qwen3.8-Flash-Next-NVFP4",
    envelope={"top_p": 0.95, "top_k": 20},
    efforts=("low", "medium", "xhigh"),
    probe_effort="xhigh",
    thinking_off={"chat_template_kwargs": {"enable_thinking": False}},
)

# Gemma 4 26B-A4B at NVFP4 (nvidia/Gemma-4-26B-A4B-NVFP4). top_p 0.95 and
# top_k 64 are the publisher's generation_config.json (temperature 1.0, no
# other term; temperature is the caller's). presence_penalty 1.0 is fixed on
# CityNav train_seen episodes 1-1,000 at the card's harness parts: without a
# penalty a turn falls into a repetition loop (one intention line cycled
# hundreds of times to the output cap) 0.296 times an episode, at 1.0 0.089
# times, about 70% fewer, every one left still a loop. Its
# chat_template.jinja reads enable_thinking alone (a <|think|> token in the
# system turn) and no effort, so the card takes one thinking-on effort, high,
# an SGLang tier the template ignores; thinking off is enable_thinking false
# (an empty thought channel) with no effort.
GEMMA4_26B_A4B = ModelCard(
    tokenizer="nvidia/Gemma-4-26B-A4B-NVFP4",
    envelope={"top_p": 0.95, "top_k": 64, "presence_penalty": 1.0},
    efforts=("high",),
    probe_effort="high",
    thinking_off={"chat_template_kwargs": {"enable_thinking": False}},
)

CARDS: dict[str, ModelCard] = {
    "inkling-small": INKLING,
    "qwen38-flash-next-nvfp4": QWEN38_FLASH_NEXT,
    "gemma4-26b-a4b-nvfp4": GEMMA4_26B_A4B,
}


def card_for(model_id: str) -> ModelCard:
    """The card for a served id; raises ``ValueError`` naming the cards."""
    card = CARDS.get(model_id.strip().lower())
    if card is None:
        raise ValueError(
            f"served model {model_id!r} has no model card (worlds/llm/model_card.py "
            f"carries {sorted(CARDS)}): serve one of those under its id "
            f"(--served-model-name), or add its card")
    return card
