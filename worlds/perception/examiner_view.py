"""One marked view of a candidate's ground for the examiner.

Every runtime mask on or beside the candidate is outlined and badged with
a numeral; the legend maps each numeral to a fid, its label and its
colour. The examiner reads the pixels under the marks and names the mark
that IS the operator's object, so a detected car can be the answer to a
car instruction rather than the lot it sits on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from worlds.util.mask_region import MaskRegion

# A mask below this many set pixels is a fleck the crop cannot show.
MIN_VALID_MASK_PIXELS = 16
# Digit badges past this crowd the crop past reading.
MAX_MARKS = 25
#: The JPEG quality of every frame a model reads, the baselines' included.
JPEG_QUALITY = 85
#: The crop spans the marks' joint box times this, plus 24 px a side.
PADDING_RATIO = 1.3
#: The marks' joint extent, in frame pixels, past which the marks farthest
#: from the lead mark are dropped (down to three).
MAX_EXTENT_PX = 1200


@dataclass(frozen=True)
class Mark:
    fid: str
    region: MaskRegion
    caption: str


def _ring_px(region: MaskRegion, x0: int, y0: int, scale: float) -> list[list[list[float]]] | None:
    """The mask's outer contour as one closed arc in crop pixels."""
    import cv2

    crop = np.ascontiguousarray(region.crop.astype(np.uint8))
    contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    ring = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(ring) < 3:
        return None
    r0, c0 = region.bbox[0], region.bbox[1]
    pts = [[(float(c) + c0 - x0) * scale, (float(r) + r0 - y0) * scale] for c, r in ring]
    pts.append(list(pts[0]))
    return [pts]


def render_marked_view(
    frame_rgb: np.ndarray | None,
    marks: list[Mark],
    *,
    target_size: int = 768,
) -> tuple[bytes, list[str]] | None:
    """Crop ``frame_rgb`` to the marks' joint extent, badge each mask, and
    return ``(jpeg, legend)``; ``None`` when nothing is drawable.

    ``marks[0]`` is the candidate's own mask when it has one and carries
    numeral 1; the rest follow in the caller's order. The legend mirrors
    that order, one line per numeral, so the numeral-to-fid binding lives
    in text the model can quote.
    """
    import cv2

    from worlds.perception.viz.mllm_overlay import render_look_overlay

    if frame_rgb is None:
        return None
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        return None
    hw = tuple(frame.shape[:2])
    marks = [
        m
        for m in marks
        if m.region is not None
        and m.region.area >= MIN_VALID_MASK_PIXELS
        and tuple(m.region.frame_shape) == hw
    ][:MAX_MARKS]
    if not marks:
        return None
    # A long candidate (a road) can spread its marks across the whole
    # frame, and a view scaled to fit them shrinks a car below the
    # glyph floor. Keep the marks nearest the lead mark until the joint
    # extent fits.
    def _extent(ms):
        b = np.asarray([m.region.bbox for m in ms], dtype=np.int64)
        return max(int(b[:, 2].max() - b[:, 0].min()), int(b[:, 3].max() - b[:, 1].min()))

    lead = marks[0]
    lr, lc = (lead.region.bbox[0] + lead.region.bbox[2]) / 2.0, (lead.region.bbox[1] + lead.region.bbox[3]) / 2.0
    while len(marks) > 3 and _extent(marks) > MAX_EXTENT_PX:
        far = max(
            range(1, len(marks)),
            key=lambda i: ((marks[i].region.bbox[0] + marks[i].region.bbox[2]) / 2.0 - lr) ** 2
            + ((marks[i].region.bbox[1] + marks[i].region.bbox[3]) / 2.0 - lc) ** 2,
        )
        marks = marks[:far] + marks[far + 1:]
    boxes = np.asarray([m.region.bbox for m in marks], dtype=np.int64)
    r0, c0 = int(boxes[:, 0].min()), int(boxes[:, 1].min())
    r1, c1 = int(boxes[:, 2].max()), int(boxes[:, 3].max())
    pad_r = int((r1 - r0 + 1) * (PADDING_RATIO - 1.0) / 2.0) + 24
    pad_c = int((c1 - c0 + 1) * (PADDING_RATIO - 1.0) / 2.0) + 24
    y0, y1 = max(0, r0 - pad_r), min(hw[0], r1 + 1 + pad_r)
    x0, x1 = max(0, c0 - pad_c), min(hw[1], c1 + 1 + pad_c)
    if y1 <= y0 or x1 <= x0:
        return None
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1, :3])
    scale = min(1.0, float(target_size) / float(max(crop.shape[:2])))
    if scale < 1.0:
        crop = cv2.resize(
            crop,
            (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    centres: list[tuple[float, float]] = []
    rings: list[list[list[list[float]]] | None] = []
    for m in marks:
        mr0, mc0, mr1, mc1 = m.region.bbox
        centres.append((((mc0 + mc1) / 2.0 - x0) * scale, ((mr0 + mr1) / 2.0 - y0) * scale))
        rings.append(_ring_px(m.region, x0, y0, scale))
    jpeg = render_look_overlay(
        crop,
        center_px=centres[0],
        center_poly_px=rings[0],
        neighbor_px=centres[1:],
        neighbor_polys_px=rings[1:],
        jpeg_quality=JPEG_QUALITY,
    )
    legend = [f"mark {i} = {m.fid}: {m.caption}" for i, m in enumerate(marks, start=1)]
    return jpeg, legend
