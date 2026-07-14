"""JPEG crop helpers for VLM examiner payloads.

Given a per-wedge RGB frame and a SAM pixel mask (boolean H x W in the
same image space), return a JPEG-encoded crop padded around the mask
bbox. The examiner wraps the bytes in an OpenAI vision content part and
sends them alongside the existing text bundle.

The helper is robot-agnostic — no SensorSpec, no depth, no world
geometry. The mask must already be in the same image space as the
frame; the caller is responsible for matching wedges.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

MIN_VALID_MASK_PIXELS = 16


def crop_for_mask(
    frame_rgb: np.ndarray | None,
    mask_pixels: np.ndarray | None,
    *,
    padding_ratio: float = 1.3,
    target_size: int = 512,
    jpeg_quality: int = 80,
) -> bytes | None:
    """Crop ``frame_rgb`` to the bbox of ``mask_pixels`` and encode as JPEG.

    The bbox is expanded by ``padding_ratio`` on each side (clamped to
    frame bounds), resized so the longer edge is ``target_size``, and
    JPEG-encoded at ``jpeg_quality``.

    Returns ``None`` when the mask has fewer than
    ``MIN_VALID_MASK_PIXELS`` truthy cells, when the bbox is empty, or
    when either array has an incompatible shape — callers should fall
    back to the text-only bundle for that observation.
    """

    if frame_rgb is None or mask_pixels is None:
        return None

    mask = np.asarray(mask_pixels)
    if mask.ndim != 2:
        return None
    if mask.dtype != bool:
        mask = mask.astype(bool, copy=False)
    if int(mask.sum()) < MIN_VALID_MASK_PIXELS:
        return None

    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        return None
    if frame.shape[:2] != mask.shape:
        return None

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return None

    y0 = int(rows.argmax())
    y1 = int(mask.shape[0] - rows[::-1].argmax())
    x0 = int(cols.argmax())
    x1 = int(mask.shape[1] - cols[::-1].argmax())

    h = max(1, y1 - y0)
    w = max(1, x1 - x0)
    cy = y0 + h / 2.0
    cx = x0 + w / 2.0
    half_h = (h * padding_ratio) / 2.0
    half_w = (w * padding_ratio) / 2.0

    H, W = mask.shape
    py0 = int(max(0, round(cy - half_h)))
    py1 = int(min(H, round(cy + half_h)))
    px0 = int(max(0, round(cx - half_w)))
    px1 = int(min(W, round(cx + half_w)))
    if py1 <= py0 or px1 <= px0:
        return None

    if frame.shape[2] == 4:
        crop = frame[py0:py1, px0:px1, :3]
    else:
        crop = frame[py0:py1, px0:px1, :]
    crop = np.ascontiguousarray(crop)
    if crop.dtype != np.uint8:
        crop = np.clip(crop, 0, 255).astype(np.uint8, copy=False)

    img = Image.fromarray(crop, mode="RGB")
    long_edge = max(img.size)
    if long_edge > target_size:
        scale = target_size / float(long_edge)
        new_w = max(1, int(round(img.size[0] * scale)))
        new_h = max(1, int(round(img.size[1] * scale)))
        resampling = getattr(Image, "Resampling", None)
        resample = (
            resampling.LANCZOS
            if resampling is not None
            else getattr(Image, "LANCZOS", 1)
        )
        img = img.resize((new_w, new_h), resample)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(jpeg_quality))
    return buf.getvalue()


__all__ = ["MIN_VALID_MASK_PIXELS", "crop_for_mask"]
