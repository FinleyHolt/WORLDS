"""OpenAI-vision content helpers for the multimodal Examiner.

The endpoint accepts the OpenAI multi-part content schema, so this module just
packages JPEG bytes into the content-part dict shape. Tool-using callers build
a multi-part user message with :func:`build_vision_user_content` and append it
to an agent's ``messages``; single-shot callers use
:func:`vision_chat_completion` to bypass the tool loop.
"""

from __future__ import annotations

import base64
from typing import Any

from .http import _chat_completions_raw
from .sampling import thinking_sampling_kwargs


def build_image_part(jpeg_bytes: bytes, *, detail: str = "high") -> dict:
    """Wrap a JPEG byte-string in the OpenAI ``image_url`` content-part shape.

    The server reads the ``data:image/jpeg;base64,...`` URL directly; no
    server-side HTTP fetch happens.
    """
    if not jpeg_bytes:
        raise ValueError("jpeg_bytes must be non-empty")
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
    }


def build_vision_user_content(
    text: str,
    jpegs: list[bytes],
    *,
    detail: str = "high",
) -> list[dict]:
    """Compose the multi-part user content list (text first, then images)."""
    content: list[dict] = [{"type": "text", "text": text}]
    for jpeg in jpegs:
        if jpeg:
            content.append(build_image_part(jpeg, detail=detail))
    return content


def vision_chat_completion(
    *,
    vllm_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int | None = None,
    temperature: float = 1.0,
    timeout: float = 14400.0,
    seed: int | None = None,
    transport_kind: str = "vlm",
    transport_subagent_id: str | None = None,
    response_format: dict | None = None,
) -> Any:
    """Single-shot (non-tool) vision chat-completion.

    ``messages`` should already contain a multi-part user message from
    :func:`build_vision_user_content`. Sampling uses Qwen3.6 thinking-mode
    values; with ``response_format`` set, xgrammar's strict grammar engages on
    the post-``</think>`` JSON span. ``max_tokens`` defaults to ``None`` so the
    server bounds the completion by ``max_model_len`` minus the prompt -- a
    fixed ceiling can be exhausted mid-``<think>`` before the closing tag.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "timeout": timeout,
        "transport_kind": transport_kind,
        **thinking_sampling_kwargs(temperature=temperature),
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    if seed is not None:
        kwargs["seed"] = int(seed)
    if response_format is not None:
        kwargs["response_format"] = response_format
    if transport_subagent_id is not None:
        kwargs["transport_subagent_id"] = transport_subagent_id
    return _chat_completions_raw(vllm_url, api_key, **kwargs)


__all__ = [
    "build_image_part",
    "build_vision_user_content",
    "vision_chat_completion",
]
