"""Sampling kwargs for Qwen3.6-35B-A3B thinking-mode calls.

Every LLM call in the pipeline runs in thinking mode: the model reasons inside
``<think>...</think>`` and the vLLM qwen3 reasoning parser routes that span
into ``message.reasoning``. Structured-output calls add
``response_format=json_schema`` strict, which xgrammar enforces only on the
post-``</think>`` JSON span.

``min_p=0.05`` floors the sampler at 5% of the top token's probability, which
removes an empty-turn failure mode (``</think><|im_end|>`` with empty content).
``presence_penalty=1.5`` and ``top_k=20`` are the model-card values;
``presence_penalty`` breaks Qwen3 thinking-loop repetition. The model card
warns ``presence_penalty > 1.5`` causes language mixing -- do not raise.
"""

from __future__ import annotations

from typing import Any


def thinking_sampling_kwargs(*, temperature: float) -> dict[str, Any]:
    """Sampling sub-kwargs for a Qwen3.6 thinking-mode call.

    Reasoner turns use ``temperature=1.0`` (model-card creative default); the
    critic uses ``0.6`` (precise default). Callers merge this into their
    request kwargs alongside ``model``, ``messages``, ``tools``, etc.
    """
    return {
        "temperature": temperature,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.05,
            "chat_template_kwargs": {"enable_thinking": True},
        },
    }
