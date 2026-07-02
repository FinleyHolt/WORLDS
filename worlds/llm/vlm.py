"""OpenAI-vision content helpers for the multimodal Examiner.

The endpoint accepts the OpenAI multi-part content schema, so this module just
packages JPEG bytes into the content-part dict shape. Tool-using callers build
a multi-part user message with :func:`build_vision_user_content` and append it
to an agent's ``messages``.
"""

from __future__ import annotations

import base64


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


__all__ = [
    "build_image_part",
    "build_vision_user_content",
]
