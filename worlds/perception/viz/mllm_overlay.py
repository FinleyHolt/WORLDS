"""Set-of-Marks renderer for the Examiner's view.

Outlines each object's own mask polygon on a nadir crop and badges it with a
numeral; the numeral-to-fid legend is text the caller writes
(``examiner_view.render_marked_view``). Marks are achromatic strokes with no
fill, so the pixels read for colour stay untouched, and every badge sits
outside its mark.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

import cv2

__all__ = [
    "render_look_overlay",
]


_LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX

# The orientation strip above the crop.
_LOOK_BAND_BGR: tuple[int, int, int] = (28, 28, 28)
# The ring a maskless mark gets at its point, fixed in delivered pixels so
# it never reads as an extent.
_POINT_RING_PX: int = 6


def _badge(
    canvas: np.ndarray,
    placed: list[tuple[float, float, float, float]],
    cx_: float,
    cy_: float,
    ax_: float,
    ay_: float,
    digit: int,
) -> None:
    """A numeral pill (glyph about 24 px, about one VLM patch cell) at the
    least-crowded of 4 diagonal offsets outside the mark, its box appended
    to ``placed``. A badge more than 12 px from its mark gets a leader line.
    """
    h, w = canvas.shape[:2]
    txt = str(digit)
    fs, th = 0.9, 2
    (tw, tht), _ = cv2.getTextSize(txt, _LABEL_FONT, fs, th)
    pw, ph = tw + 12, tht + 10
    cands = []
    for sx_, sy_ in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
        px_ = cx_ + sx_ * (ax_ + 5) + (0 if sx_ > 0 else -pw)
        py_ = cy_ + sy_ * (ay_ + 5) + (0 if sy_ > 0 else -ph)
        px_ = min(max(px_, 1.0), w - pw - 1.0)
        py_ = min(max(py_, 1.0), h - ph - 1.0)
        bb = (px_, py_, px_ + pw, py_ + ph)
        crowd = 0.0
        for ob in placed:
            ix = max(0.0, min(bb[2], ob[2]) - max(bb[0], ob[0]))
            iy = max(0.0, min(bb[3], ob[3]) - max(bb[1], ob[1]))
            crowd += ix * iy
        cands.append((crowd, bb))
    _, bb = min(cands, key=lambda c: c[0])
    x0_, y0_, x1_, y1_ = (int(round(v)) for v in bb)
    # leader line first (under the pill): badge center -> mark edge
    bcx_, bcy_ = (x0_ + x1_) / 2.0, (y0_ + y1_) / 2.0
    dx_, dy_ = cx_ - bcx_, cy_ - bcy_
    dn_ = max((dx_ * dx_ + dy_ * dy_) ** 0.5, 1e-6)
    # point on the mark's extent boundary toward the badge
    ex_ = cx_ - dx_ / dn_ * ax_
    ey_ = cy_ - dy_ / dn_ * ay_
    gap_ = ((ex_ - bcx_) ** 2 + (ey_ - bcy_) ** 2) ** 0.5
    if gap_ > 12.0:
        cv2.line(canvas, (int(bcx_), int(bcy_)), (int(ex_), int(ey_)),
                 (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(canvas, (int(bcx_), int(bcy_)), (int(ex_), int(ey_)),
                 (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0_, y0_), (x1_, y1_), (0, 0, 0), -1)
    cv2.rectangle(canvas, (x0_, y0_), (x1_, y1_), (255, 255, 255), 1,
                  cv2.LINE_AA)
    cv2.putText(canvas, txt, (x0_ + 6, y1_ - 6), _LABEL_FONT, fs,
                (255, 255, 255), th, cv2.LINE_AA)
    placed.append(bb)


# A mark is the object's own mask polygon, never a proxy shape, given as
# OPEN arcs (the parts of its ring in frame): a shape wholly inside is one
# arc whose ends coincide, and a clipped one draws no edge along the cut.
def _has_poly(arcs) -> bool:
    """True when ``arcs`` holds a footprint to outline; a flat vertex list
    (which would draw as scatter) raises."""
    if not arcs:
        return False
    if any(not isinstance(a, (list, tuple)) or len(a) < 2
           or not isinstance(a[0], (list, tuple)) for a in arcs):
        raise TypeError(
            "poly must be a list of OPEN arcs [[[x, y], ...], ...] "
            "(a ring clipped to the view box), not a flat "
            f"vertex list; got {arcs[0]!r}")
    return True


def _poly_outline(
    canvas: np.ndarray,
    placed: list[tuple[float, float, float, float]],
    arcs,
    thick: int,
) -> tuple[float, float, float, float]:
    """Draw a mark's arcs, append their extent to ``placed``, and return the
    badge anchor ``(cx, cy, half_w, half_h)`` of the DRAWN extent."""
    runs = [np.asarray([[int(round(float(a_))), int(round(float(b_)))]
                        for a_, b_ in arc], dtype=np.int32)
            for arc in arcs if len(arc) >= 2]
    # A linear mark (area small against extent, e.g. a road centreline) is
    # traced at least 4 px thick, else it vanishes into the photograph.
    _lin = False
    for r_ in runs:
        xs_, ys_ = r_[:, 0], r_[:, 1]
        ext = max(float(xs_.max() - xs_.min()),
                  float(ys_.max() - ys_.min()))
        if ext < 8.0:
            continue
        area = cv2.contourArea(r_)
        if area / (ext * ext) < 0.06:
            _lin = True
            break
    if _lin:
        thick = max(thick, 4)
    cv2.polylines(canvas, runs, False, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.polylines(canvas, runs, False, (255, 255, 255), thick,
                  cv2.LINE_AA)
    xs = np.concatenate([r[:, 0] for r in runs])
    ys = np.concatenate([r[:, 1] for r in runs])
    placed.append((float(xs.min()), float(ys.min()),
                   float(xs.max()), float(ys.max())))
    # A clipped shape anchors its badge to the visible part.
    return (float((xs.min() + xs.max()) / 2.0),
            float((ys.min() + ys.max()) / 2.0),
            float(xs.max() - xs.min()) / 2.0,
            float(ys.max() - ys.min()) / 2.0)


def render_look_overlay(
    rgb: np.ndarray,
    *,
    center_px: tuple[float, float],
    center_poly_px: Sequence[tuple[float, float]] | None,
    neighbor_px: Sequence[tuple[float, float]],
    neighbor_polys_px: Sequence[Sequence[tuple[float, float]] | None],
    jpeg_quality: int = 85,
) -> bytes:
    """Mark the center object (numeral 1, 3 px outline) and its neighbours
    (2.., 1 px, in the caller's order) on an (H, W, 3) uint8 RGB crop
    without occluding any object's pixels, under an "N up" band; return
    JPEG bytes.

    Each mark is its mask's achromatic outline (white stroke, dark halo, no
    fill); a maskless mark gets a small fixed ring at its point. The digit
    badge plus text legend follows OmniParser (arXiv:2408.00203).
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be a (H, W, 3) ndarray")
    canvas = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    w = canvas.shape[1]

    # Outlines first, neighbours under the center, then badges, placed
    # against everything already drawn.
    placed: list[tuple[float, float, float, float]] = []  # occupied px boxes

    cx, cy = float(center_px[0]), float(center_px[1])
    specs: list[dict] = [{"x": cx, "y": cy, "poly": center_poly_px,
                          "thick": 3, "digit": 1}]
    for digit, (nb, poly) in enumerate(zip(neighbor_px, neighbor_polys_px, strict=True), start=2):
        specs.append({"x": float(nb[0]), "y": float(nb[1]), "poly": poly, "thick": 1, "digit": digit})
    for sp in reversed(specs):
        if _has_poly(sp["poly"]):
            sp["anchor"] = _poly_outline(canvas, placed, sp["poly"], sp["thick"])
        else:
            # No mask: a small ring at the point for the badge to point at.
            _rx, _ry = int(round(sp["x"])), int(round(sp["y"]))
            cv2.circle(canvas, (_rx, _ry), _POINT_RING_PX + 1, (0, 0, 0),
                       2, cv2.LINE_AA)
            cv2.circle(canvas, (_rx, _ry), _POINT_RING_PX, (255, 255, 255),
                       1, cv2.LINE_AA)
            placed.append((sp["x"] - _POINT_RING_PX, sp["y"] - _POINT_RING_PX,
                           sp["x"] + _POINT_RING_PX, sp["y"] + _POINT_RING_PX))
            sp["anchor"] = (sp["x"], sp["y"],
                            float(_POINT_RING_PX), float(_POINT_RING_PX))
    for sp in reversed(specs):
        ax_, ay_ = sp["anchor"][2], sp["anchor"][3]
        _badge(canvas, placed, sp["anchor"][0], sp["anchor"][1], ax_, ay_, sp["digit"])

    # The band holds only the orientation; all naming is in the text legend.
    band_h = 20
    band = np.full((band_h, w, 3), _LOOK_BAND_BGR, np.uint8)
    _bt = "N up"
    (nw, _), _ = cv2.getTextSize(_bt, _LABEL_FONT, 0.45, 1)
    cv2.putText(band, _bt, (w - nw - 6, 14), _LABEL_FONT, 0.45,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(band, _bt, (w - nw - 6, 14), _LABEL_FONT, 0.45,
                (230, 230, 230), 1, cv2.LINE_AA)
    out = np.vstack([band, canvas])

    ok, buf = cv2.imencode(
        ".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed on look overlay")
    return bytes(buf.tobytes())
