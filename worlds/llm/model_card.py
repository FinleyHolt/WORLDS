"""The client's half of the paper's model card: Inkling's tokenizer and its
sampling envelope (every thinking-mode call samples under it).
"""

from __future__ import annotations

#: The served alias the paper's runs discovered.
INKLING_ALIAS = "inkling-small"
#: The HF tokenizer repo behind that alias.
INKLING_TOKENIZER = "thinkingmachines/Inkling-Small-NVFP4"

# Inkling ships no sampling recommendation (no generation_config.json), so
# this envelope is a permissive choice; it carries no presence penalty.
# Response length is set separately by the chat template's `reasoning_effort`
# field (sampling.thinking_sampling_kwargs), which defaults to 0.9 when omitted.
SAMPLING_ENVELOPE: dict[str, float | int] = {"top_p": 0.95, "top_k": 64}
