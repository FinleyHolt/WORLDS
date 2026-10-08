"""A recorded frame registered on the map's imagery, as the station registered each frame it served.

The station's corrector rendered the map's ortho at the frame's posed
camera (the expected view, at a quarter of the frame's pixels), read the
edge structure of both (the gradient normalised against its median as a
noise floor, squared into its structure tensor), and correlated the centre
half of the render across the whole frame. The peak is how far the frame's
content sits from where the chain put it; through the projector's
Jacobian at the point under the camera it is the ground shift to add to
the camera's position. A peak under :data:`RESPONSE_MIN` is a frame the map
does not hold there, and the frame is not registered.

What the frame is registered against is the map's ortho on the bake's
grid (``--ortho``): a north-up RGB raster over the bake's bounds, row 0 at
their north edge. The ground is flat at the block's floor.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from benchmarks.citynav.paths import tile_stem
from benchmarks.flight.recording import Boresight, camera_to_enu, ground_corners

#: A correlation peak under this is refused: the frame met structure the map does not hold.
RESPONSE_MIN = 0.4
#: The frame and the expected view are read at this fraction of the frame's pixels.
DOWN = 4
#: The part of the expected view, about its centre, that is searched for across the frame.
TEMPLATE_FRACTION = 0.5


class MapOrtho:
    """The map's imagery over ``map_name``'s bake bounds."""

    def __init__(self, path: str | Path, map_name: str) -> None:
        b = json.loads(Path(f"{tile_stem(map_name)}_meta.json").read_text())["bounds"]
        self.x0, self.y0, self.x1, self.y1 = (float(b[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
        Image.MAX_IMAGE_PIXELS = None
        self.rgb = np.asarray(Image.open(path).convert("RGB"))
        rows, cols = self.rgb.shape[:2]
        self.ppm = cols / (self.x1 - self.x0)
        if abs(rows / (self.y1 - self.y0) - self.ppm) > 1e-3 * self.ppm:
            raise ValueError(f"{path} is {cols}x{rows} px, not the {map_name} bake's "
                             f"{self.x1 - self.x0:.1f} x {self.y1 - self.y0:.1f} m extent")

    def view(self, corners: list[tuple[float, float]], w: int, h: int) -> np.ndarray:
        """The map as a ``w x h`` frame whose corner pixels ``[TL, TR, BR, BL]``
        lie on the ground at ``corners``; ``ValueError`` past the bounds."""
        if not all(self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1 for x, y in corners):
            raise ValueError("the frame reaches off the map")
        rows = self.rgb.shape[0]
        src = np.float32([[(x - self.x0) * self.ppm, (rows - 1) - (y - self.y0) * self.ppm] for x, y in corners])
        dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        return cv2.warpPerspective(self.rgb, cv2.getPerspectiveTransform(src, dst), (w, h),
                                   flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def register(self, rgb: np.ndarray, b: Boresight, *, xy: tuple[float, float], agl_m: float,
                 heading_deg: float, roll_deg: float, pitch_deg: float) -> dict:
        """The frame as the camera took it (not turned), posed at ``xy`` and
        ``agl_m`` with the airframe's attitude (``pitch_deg`` positive nose
        down), registered on this map: ``applied`` with the ``shift_e_m`` and
        ``shift_n_m`` to add to the camera's position, or ``why`` not."""
        h, w = rgb.shape[:2]
        fx = w / (2.0 * math.tan(math.radians(b.hfov_deg) / 2.0))
        fy = h / (2.0 * math.tan(math.radians(b.vfov_deg) / 2.0))
        att = {"heading_deg": heading_deg, "roll_deg": roll_deg, "pitch_deg": pitch_deg}
        sw, sh = w // DOWN, h // DOWN
        try:
            view = self.view(ground_corners(sw, sh, fx * sw / w, fy * sh / h, b, xy=xy, agl_m=agl_m, **att), sw, sh)
        except ValueError as exc:
            return {"applied": False, "why": str(exc)}
        du, dv, response = offset(rgb, view)
        # d = J (N - T), J the projector's pixels per metre of ground about the point under the camera.
        to_cam = camera_to_enu(b, **att).T

        def pixel(e: float, n: float) -> np.ndarray:
            x, y, z = to_cam @ np.array([e, n, -agl_m])
            return np.array([fx * x / z, fy * y / z])

        o = pixel(0.0, 0.0)
        de, dn = -np.linalg.solve(np.column_stack([pixel(1.0, 0.0) - o, pixel(0.0, 1.0) - o]), [du, dv])
        record = {"applied": False, "response": round(response, 4)}
        if not (math.isfinite(de) and math.isfinite(dn)):
            record["why"] = "the frame's offset put the camera nowhere"
        elif response < RESPONSE_MIN:
            record["why"] = f"the frame does not register: response {response:.2f} under {RESPONSE_MIN}"
        else:
            record.update(applied=True, shift_e_m=float(de), shift_n_m=float(dn))
        return record


def structure(gray: np.ndarray, down: int) -> np.ndarray:
    """The edge structure at ``1/down`` of ``gray``'s size, ``(3, h, w)``:
    the structure tensor of the gradient normalised against its median."""
    small = gray if down == 1 else cv2.resize(gray, (gray.shape[1] // down, gray.shape[0] // down),
                                              interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag2 = gx * gx + gy * gy
    floor = max(float(np.sqrt(np.percentile(mag2, 50))), 1e-6)
    norm = np.sqrt(mag2 + floor * floor)
    nx, ny = gx / norm, gy / norm
    return np.stack([cv2.GaussianBlur(c, (0, 0), 1.0) for c in (nx * nx, ny * ny, math.sqrt(2.0) * nx * ny)])


def joint_ncc(window: np.ndarray, template: np.ndarray) -> np.ndarray | None:
    """Normalised cross-correlation of two stacks of maps, the mean and the
    norm taken over the whole stack: the cosine between the template and
    each window position. None for a template with no structure."""
    t = template - float(template.mean())
    t_norm = float(np.sqrt((t * t).sum()))
    if t_norm < 1e-6:
        return None
    kh, kw = template.shape[1:]
    n = float(template.size)
    num = sum(cv2.matchTemplate(np.ascontiguousarray(w), np.ascontiguousarray(tc), cv2.TM_CCORR)
              for w, tc in zip(window, t))
    oh, ow = window.shape[1] - kh + 1, window.shape[2] - kw + 1

    def box(a: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(np.ascontiguousarray(a), -1, (kw, kh), normalize=False, anchor=(0, 0),
                             borderType=cv2.BORDER_CONSTANT)[:oh, :ow]

    w_sum, w_sq = sum(box(w) for w in window), sum(box(w * w) for w in window)
    return num / np.maximum(t_norm * np.sqrt(np.maximum(w_sq - w_sum * w_sum / n, 0.0)), 1e-6)


def offset(frame_rgb: np.ndarray, view_rgb: np.ndarray) -> tuple[float, float, float]:
    """``(du, dv, response)``: the frame's content sits ``(du, dv)`` frame
    pixels from where the view (at ``1/DOWN`` of the frame's size) puts it,
    and the correlation's peak."""
    a = structure(cv2.cvtColor(view_rgb, cv2.COLOR_RGB2GRAY), 1)
    b = structure(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), DOWN)
    _c, h, w = a.shape
    th, tw = int(h * TEMPLATE_FRACTION), int(w * TEMPLATE_FRACTION)
    y0, x0 = (h - th) // 2, (w - tw) // 2
    score = joint_ncc(b, a[:, y0:y0 + th, x0:x0 + tw])
    if score is None:
        return float("nan"), float("nan"), 0.0
    _lo, peak, _at_lo, at = cv2.minMaxLoc(score)
    return float(at[0] - x0) * DOWN, float(at[1] - y0) * DOWN, float(peak)
