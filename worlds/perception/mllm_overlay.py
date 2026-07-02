"""Catalogue-prior overlay for MLLM examiner calls.

Renders the planner-authored catalogue polygons onto the raw camera
crop and returns JPEG bytes. The polygons are drawn as solid thin
white outlines with a low-alpha white fill; the anchor target gets a
thicker outline and a ``TARGET `` label prefix so the MLLM can tell
which polygon the per-anchor questions are about.

There is no SAM layer here. SAM continues to populate the world-state
ObjectGraph upstream of the examiner (per-frame `/segment` -> geolocate
-> world_tracker -> upsert); the examiner's view of the world is the
raw crop plus this overlay, and the VLM identifies dynamic objects
from raw pixels.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise ImportError(
        "perception.mllm_overlay requires opencv-python. "
        "Install via `micromamba install -n drone -y opencv` or pip."
    ) from exc

__all__ = ["render_prior_overlay"]


_OUTLINE_BGR: tuple[int, int, int] = (255, 255, 255)  # white
_FILL_BGR: tuple[int, int, int] = (255, 255, 255)  # white
_FILL_ALPHA: float = 0.20
_OUTLINE_THICKNESS_TARGET: int = 3
_OUTLINE_THICKNESS_DEFAULT: int = 2
_LABEL_FONT_SCALE: float = 0.7


def _draw_polygon_label(
    img: np.ndarray,
    text: str,
    pos: tuple[int, int],
    *,
    is_target: bool,
) -> None:
    """Stroke-white-on-black label at a polygon centroid."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = _LABEL_FONT_SCALE * (1.05 if is_target else 1.0)
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(img.shape[1] - tw, pos[0] - tw // 2))
    y = max(th, min(img.shape[0] - 2, pos[1] + th // 2))
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_prior_overlay(
    rgb: np.ndarray,
    prior_polys: Sequence[Mapping[str, Any]] | None,
    *,
    jpeg_quality: int = 85,
    step_idx: int | None = None,
    max_steps: int | None = None,
) -> bytes:
    """Render the catalogue-prior overlay and return JPEG bytes.

    ``rgb`` is an (H, W, 3) uint8 array in RGB order. ``prior_polys`` is
    the list emitted by ``perception.viewpoint.overlay.build_prior_polys_ortho``;
    each entry carries a ``mask`` (bool ndarray (H, W)), a ``label``
    string (``C<id> <name>``, with ``TARGET `` prefix on the anchor),
    a ``pixel_centroid`` (cx, cy), and an ``is_target`` flag.

    Polygons render as 20% white fill plus a solid white outline (3 px
    on the target, 2 px otherwise). Polygons whose mask has no True
    pixels in the canvas frame are skipped silently. ``step_idx``
    stamps an optional ``step N/M`` counter on the top-right corner.
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be a (H, W, 3) ndarray")

    if rgb.dtype != np.uint8:
        if np.issubdtype(rgb.dtype, np.floating):
            rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            rgb_u8 = rgb.astype(np.uint8)
    else:
        rgb_u8 = rgb
    canvas_bgr = cv2.cvtColor(np.ascontiguousarray(rgb_u8), cv2.COLOR_RGB2BGR)
    h, w = canvas_bgr.shape[:2]

    for poly in prior_polys or []:
        mask = poly.get("mask")
        if not isinstance(mask, np.ndarray):
            continue
        if mask.shape != (h, w):
            continue
        if mask.dtype != bool:
            mask_bool = mask.astype(bool, copy=False)
        else:
            mask_bool = mask
        if not mask_bool.any():
            continue

        is_target = bool(poly.get("is_target"))
        thickness = (
            _OUTLINE_THICKNESS_TARGET if is_target else _OUTLINE_THICKNESS_DEFAULT
        )

        mask_u8 = mask_bool.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        # 20% white fill via alpha-blend over the canvas.
        overlay = canvas_bgr.copy()
        cv2.drawContours(overlay, contours, -1, _FILL_BGR, cv2.FILLED)
        cv2.addWeighted(
            overlay, _FILL_ALPHA, canvas_bgr, 1.0 - _FILL_ALPHA, 0, canvas_bgr
        )
        # Solid white outline on top of the fill.
        cv2.drawContours(canvas_bgr, contours, -1, _OUTLINE_BGR, thickness)

        label = str(poly.get("label") or poly.get("short_id") or "")
        if not label:
            continue
        centroid_raw = poly.get("pixel_centroid")
        if isinstance(centroid_raw, (tuple, list)) and len(centroid_raw) == 2:
            centroid = (int(centroid_raw[0]), int(centroid_raw[1]))
        else:
            ys, xs = np.where(mask_bool)
            centroid = (int(xs.mean()), int(ys.mean()))
        _draw_polygon_label(canvas_bgr, label, centroid, is_target=is_target)

    if step_idx is not None:
        _draw_step_counter(canvas_bgr, int(step_idx), max_steps)

    ok, buf = cv2.imencode(
        ".jpg", canvas_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed on prior overlay")
    return bytes(buf.tobytes())


def _draw_step_counter(
    canvas_bgr: np.ndarray, step_idx: int, max_steps: int | None
) -> None:
    """Stamp ``step N/M`` (or ``step N`` when max is None) on the top-right.

    Black stroke behind white fill so the label stays legible over any
    sky or roof colour. cv2 writes in BGR; (255, 255, 255) is white,
    (0, 0, 0) is black.
    """
    if max_steps is not None and max_steps > 0:
        text = f"step {step_idx}/{int(max_steps)}"
    else:
        text = f"step {step_idx}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = canvas_bgr.shape[:2]
    # Scale text to ~3% of frame height so it stays readable across
    # 224x224 native and 672x378 flightsim renderings.
    scale = max(0.45, h * 0.003)
    thickness = max(1, int(round(scale * 2.0)))
    (tw, th), _baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = max(4, int(round(scale * 6)))
    x = max(0, w - tw - pad)
    y = pad + th
    cv2.putText(
        canvas_bgr, text, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas_bgr,
        text,
        (x, y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
