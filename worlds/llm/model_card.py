"""The client's half of the paper's model card: Inkling's tokenizer and its
sampling envelope.

The tokenizer repo sizes prompts and meters responses; the envelope is what
every thinking-mode call samples under, whatever alias the endpoint serves.
The serve-side half of the model's facts (model path, parsers, TP,
spec-decode composition) lives with the serve — serve and client run on
different boxes, so each layer carries only the fields it consumes.
"""

from __future__ import annotations

#: The served alias the paper's runs discovered (the configs' ``llm_model``).
INKLING_ALIAS = "inkling-small"
#: The HF tokenizer repo behind that alias.
INKLING_TOKENIZER = "thinkingmachines/Inkling-Small-NVFP4"

# Thinking Machines publishes no sampling recommendation for Inkling — no
# generation_config.json in the BF16 or the NVFP4 repo, nothing in the
# model card. This is a permissive envelope, not a card-derived one, and it
# declares no presence penalty, so a request carries no presence_penalty key.
#
# Response length is governed separately by the chat template's
# `reasoning_effort` request field ({none:0.0, minimal:0.1, low:0.2,
# medium:0.7, high:0.9, max:0.99}, or a raw float in [0.0, 0.99]), which
# DEFAULTS TO 0.9 when the request omits it — the expensive end.
SAMPLING_ENVELOPE: dict[str, float | int] = {"top_p": 0.95, "top_k": 64}
