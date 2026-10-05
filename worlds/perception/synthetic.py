"""The gt_perfect perception tier: a perfect sensor over ground-truth objects.

Emits the TRUE footprint mask plus the offline ground-truth colour for every
GT object whose footprint lies in the crop, with confidence 1 and zero
position noise. It is a diagnostic UPPER BOUND, never a headline: it answers
whether an SR ceiling is a perception cap (a better sensor moves it) or
cue/reasoning ambiguity (it does not).

Robot-agnostic: takes ``list[GTObject]``; the bench converts its own object
schema at its own seam (``worlds/bench/perception_adapter.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from worlds.perception.detection import DetectedObject
from worlds.perception.observation import Observation
from worlds.util.mask_region import MaskRegion


@dataclass
class GTObject:
    """A ground-truth landmark the perfect sensor emits."""

    world_xy: tuple[float, float]  # centroid in world frame (metres)
    label: str  # class noun ("car", "building"); never a catalogue name
    class_hint: str  # coarse class bucket downstream graphs group by
    object_type: str  # raw source-dataset type string (metadata only)
    id: int | str  # stable source-dataset identifier
    # World-space footprint polygon, rasterised into the true mask.
    contour: list[tuple[float, float]] | None = None
    # The offline GT colour table row ({"color", "color_conf"}), injected
    # onto the detection so it rides to the colour surface like a perceived
    # attribute.
    attributes: dict[str, str] = field(default_factory=dict)
    # Annotated extent (dx, dy, dz) in metres; consumed only by the
    # world-contour tightness gate, never surfaced.
    dimension: tuple[float, float, float] | None = None


@dataclass
class GTPerfectPerception:
    """Deterministic perfect sensor for the gt_perfect diagnostic tier.

    The mask is the object's TRUE footprint: the contour rasterised by the
    exact inverse of the ortho projector's affine
    (``geolocate.project_mask_to_tile_cells_ortho``: ``world = FL + u·(FR−FL)
    + v·(BL−FL)`` over ``obs.ortho_view_corners_xy``), so the projected
    ground footprint round-trips to the GT cells. Detections then flow
    through the unchanged geolocate → tracker → upsert path like a real
    detection.

    Anti-cheat: ``detect`` never reads ``instruction_hint``; the colour is
    the object's true appearance from the offline cue-independent table,
    never the cue; ``label`` is a class noun set by the seam, never a
    catalogue name.
    """

    objects: list[GTObject]
    # Footprint raster resolution. The ortho projector normalises the mask
    # by its own (h, w) onto the view square, so any square resolution that
    # clears the projector's ~16 px floor is correct; 768 keeps a ~4 m car
    # in a 100-200 m view square well above it.
    mask_px: int = 768
    # Floor on the rasterised pixel count so the projector never drops a
    # real object for being small.
    min_blob_px: int = 24
    # Per-stop detection cap; 0 = every in-crop object.
    max_per_step: int = 0

    def reset(self) -> None:
        return  # stateless; the runner's per-episode reset is a no-op

    def detect(
        self,
        obs: Observation,
        pose_xy: tuple[float, float],
        instruction_hint: str | None = None,
    ) -> list[DetectedObject]:
        del pose_xy, instruction_hint  # perfect sensor: no falloff, no task hint
        corners = getattr(obs, "ortho_view_corners_xy", None)
        h = w = int(self.mask_px)

        # The inverse of the view-square affine, resolved once: M maps
        # (u, v) -> world offset from FL, inverted to take world -> (u, v).
        inv = None
        fl = None
        if corners is not None:
            fl = (float(corners[0][0]), float(corners[0][1]))
            fr = (float(corners[1][0]), float(corners[1][1]))
            bl = (float(corners[3][0]), float(corners[3][1]))
            m00, m01 = fr[0] - fl[0], bl[0] - fl[0]
            m10, m11 = fr[1] - fl[1], bl[1] - fl[1]
            det = m00 * m11 - m01 * m10
            if abs(det) < 1e-9:
                return []
            inv = (m11 / det, -m01 / det, -m10 / det, m00 / det)

        x_min, y_min, x_max, y_max = obs.world_window
        span_x = max(x_max - x_min, 1e-6)
        span_y = max(y_max - y_min, 1e-6)

        def world_to_uv(x: float, y: float) -> tuple[float, float]:
            if inv is not None and fl is not None:
                dx, dy = x - fl[0], y - fl[1]
                return inv[0] * dx + inv[1] * dy, inv[2] * dx + inv[3] * dy
            return (x - x_min) / span_x, (y_max - y) / span_y  # axis-aligned

        detections: list[DetectedObject] = []
        for obj in self.objects:
            ox, oy = float(obj.world_xy[0]), float(obj.world_xy[1])
            cu, cv = world_to_uv(ox, oy)
            # In-crop gate: the whole view square, so a corner car is seen.
            if not (-1e-6 <= cu <= 1.0 + 1e-6 and -1e-6 <= cv <= 1.0 + 1e-6):
                continue
            mask = self._footprint_mask(obj, world_to_uv, h, w, cu, cv)
            if not mask.any():
                continue
            rs, cs = np.where(mask)
            bbox = (int(rs.min()), int(cs.min()), int(rs.max()), int(cs.max()))
            world_contour = self._tight_world_contour(obj)
            detections.append(
                DetectedObject(
                    world_xy=(ox, oy),
                    label=obj.label or obj.object_type or "object",
                    confidence=1.0,
                    class_hint=obj.class_hint or "pois",
                    source_tier="gt_perfect",
                    metadata={
                        "source_id": obj.id,
                        "object_type": str(obj.object_type),
                        **({"world_contour": world_contour} if world_contour else {}),
                    },
                    attributes=dict(obj.attributes),
                    mask=MaskRegion.from_full(mask, bbox=bbox),
                )
            )
            if self.max_per_step and len(detections) >= self.max_per_step:
                break
        return detections

    # A footprint polygon rides the row boundary; 16 vertices keeps a car or
    # building outline faithful at trivial byte cost.
    _CONTOUR_MAX_VERTS = 16

    def _tight_world_contour(self, obj: GTObject) -> list[list[float]] | None:
        """The contour, tightness-gated, anchored at the GT centroid,
        decimated to 16 vertices and closed, or ``None``.

        CityRefer car contours are loose annotation hulls (shoelace area
        over dx·dy median 3.4x, measured over three blocks); buildings are
        usable (median 1.35x). A contour is stamped only when
        ``area <= 1.6·dx·dy`` with both dims in (0.5, 100) m, so buildings
        and lots pass and cars almost never do. That is correct: a loose
        hull on a car would poison the geometry this tier exists to fix.
        """
        contour = obj.contour
        if not contour or len(contour) < 3:
            return None
        dims = obj.dimension
        if dims is None or len(dims) < 2:
            return None
        dx, dy = float(dims[0]), float(dims[1])
        if not (0.5 < dx < 100.0 and 0.5 < dy < 100.0):
            return None
        con = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        if con.shape[0] >= 2 and np.allclose(con[0], con[-1]):
            con = con[:-1]
        if con.shape[0] < 3:
            return None
        x, y = con[:, 0], con[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        if area > 1.6 * dx * dy:
            return None
        con = con + (np.asarray(obj.world_xy, dtype=np.float64) - con.mean(axis=0))
        if con.shape[0] > self._CONTOUR_MAX_VERTS:
            con = con[:: int(math.ceil(con.shape[0] / self._CONTOUR_MAX_VERTS))]
        ring = [[round(float(px), 2), round(float(py), 2)] for px, py in con]
        return ring + [list(ring[0])]

    def _footprint_mask(self, obj: GTObject, world_to_uv, h, w, cu, cv) -> np.ndarray:
        """Rasterise ``obj.contour`` into an (h, w) bool mask in crop pixels.

        Each vertex maps world -> (u, v) -> pixel (col = u·(w−1), row =
        v·(h−1)), the exact inverse of the projector's forward affine. The
        polygon is translated so its vertex mean sits on ``obj.world_xy``:
        CityRefer contours drift up to ~16 m from the canonical position,
        and the perceived location must be the point the ring is scored
        against. A centroid disc tops the raster up to ``min_blob_px``.
        """
        mask = np.zeros((h, w), dtype=bool)
        contour = obj.contour
        if contour and len(contour) >= 3:
            from matplotlib.path import Path as MplPath

            con = np.asarray(contour, dtype=np.float64)
            if len(con) >= 4 and np.allclose(con[0], con[-1]):
                con = con[:-1]
            con = con + (np.asarray(obj.world_xy, dtype=np.float64) - con.mean(axis=0))
            poly_px = np.array(
                [
                    [u * (w - 1), v * (h - 1)]
                    for (u, v) in (world_to_uv(float(px), float(py)) for px, py in con)
                ],
                dtype=np.float64,
            )
            c0 = max(0, int(np.floor(poly_px[:, 0].min())))
            c1 = min(w - 1, int(np.ceil(poly_px[:, 0].max())))
            r0 = max(0, int(np.floor(poly_px[:, 1].min())))
            r1 = min(h - 1, int(np.ceil(poly_px[:, 1].max())))
            if c1 >= c0 and r1 >= r0:
                cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
                pts = np.stack([cc.ravel() + 0.0, rr.ravel() + 0.0], axis=1)
                mask[r0 : r1 + 1, c0 : c1 + 1] = (
                    MplPath(poly_px).contains_points(pts).reshape(rr.shape)
                )
        if int(mask.sum()) < self.min_blob_px:
            self._paint_centroid_disc(mask, h, w, cu, cv)
        return mask

    def _paint_centroid_disc(self, mask, h, w, cu, cv) -> None:
        row = int(round(cv * (h - 1)))
        col = int(round(cu * (w - 1)))
        if not (0 <= row < h and 0 <= col < w):
            return
        radius = max(2.0, math.sqrt(self.min_blob_px / math.pi) + 1.0)
        r_int = int(math.ceil(radius))
        r0, r1 = max(0, row - r_int), min(h, row + r_int + 1)
        c0, c1 = max(0, col - r_int), min(w, col + r_int + 1)
        rr, cc = np.ogrid[r0:r1, c0:c1]
        mask[r0:r1, c0:c1] |= (rr - row) ** 2 + (cc - col) ** 2 <= radius * radius


__all__ = ["GTObject", "GTPerfectPerception"]
