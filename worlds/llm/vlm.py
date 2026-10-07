"""OpenAI-vision content helpers for the multimodal Examiner."""

from __future__ import annotations

import base64


def build_image_part(jpeg_bytes: bytes) -> dict:
    """Wrap JPEG bytes as an OpenAI ``image_url`` data-URL part at ``detail: high``."""
    if not jpeg_bytes:
        raise ValueError("jpeg_bytes must be non-empty")
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
    }


def build_vision_user_content(text: str, jpegs: list[bytes]) -> list[dict]:
    """Compose the multi-part user content list (text first, then images)."""
    content: list[dict] = [{"type": "text", "text": text}]
    for jpeg in jpegs:
        if jpeg:
            content.append(build_image_part(jpeg))
    return content


__all__ = [
    "build_image_part",
    "build_vision_user_content",
]
