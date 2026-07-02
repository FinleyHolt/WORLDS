"""Catalogue-prior overlay builder for the MLLM examiner.

:func:`build_prior_polys_ortho` emits per-feature masks and the
matching ``cityref_table`` rows for the ortho (``citynav_native``)
examiner image. Consumed by
:func:`perception.mllm_overlay.render_prior_overlay`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class TileBounds:
    """Minimal description of a prebake tile's world-grid layout
    (``x_min``, ``y_min``, ``cell_size_m``, ``grid_shape``)."""

    x_min: float
    y_min: float
    cell_size_m: float
    grid_shape: tuple[int, int]


def _rasterize_cells_to_mask(
    cells: Sequence[Sequence[int]],
    bounds: TileBounds,
    world_to_px: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Project a feature's tile-grid cell list onto the image plane.

    Each cell is a unit square of side ``bounds.cell_size_m`` in world
    metres; its four corners project through ``world_to_px`` (the
    homography ``cv2.getPerspectiveTransform(view_corners_xy ->
    image_corners)``) to a quadrilateral in pixel space. ``cv2.fillPoly``
    unions the per-cell quads into a single binary mask suitable for
    ``cv2.findContours``.
    """
    if not cells:
        return np.zeros((img_h, img_w), dtype=bool)
    cs = float(bounds.cell_size_m)
    half = cs / 2.0
    quads: list[np.ndarray] = []
    h_t = world_to_px.astype(np.float64, copy=False)
    for cell in cells:
        try:
            r = float(cell[0])
            c = float(cell[1])
        except (TypeError, IndexError, ValueError):
            continue
        cx = bounds.x_min + (c + 0.5) * cs
        cy = bounds.y_min + (r + 0.5) * cs
        corners_w = np.array(
            [
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half],
                [cx - half, cy + half],
            ],
            dtype=np.float64,
        )
        pts_h = np.column_stack([corners_w, np.ones(4)])
        proj = pts_h @ h_t.T
        denom = proj[:, 2]
        if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-9):
            continue
        px = proj[:, 0] / denom
        py = proj[:, 1] / denom
        quad = np.column_stack([px, py]).astype(np.int32)
        quads.append(quad)
    if not quads:
        return np.zeros((img_h, img_w), dtype=bool)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, quads, 1)
    return mask.astype(bool)


def build_prior_polys_ortho(
    *,
    rgb_shape: tuple[int, int],
    features: Mapping[str, Sequence[Mapping[str, Any]]],
    bounds: TileBounds,
    view_corners_xy: Sequence[tuple[float, float]],
    fids_to_render: Sequence[str],
    target_fid: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the catalogue-prior polygon set for the ortho examiner image.

    Selects the catalogue features whose ``cityref_id`` (formatted as
    ``cityref_<id>``) appears in ``fids_to_render``, rasterises each
    one's tile-grid footprint to an image-resolution mask via the
    view-square homography,
    and packages everything ``perception.mllm_overlay.render_prior_overlay``
    needs to draw the overlay.

    Args:
        rgb_shape: ``(H, W)`` of the canvas the overlay will be rendered
            on. The masks come out at this resolution.
        features: per-class lists of feature dicts (the ``base_features``
            mapping that ``benchmark.citynav.run_citynav`` loads from
            ``<block>_features.json``).
        bounds: tile-grid layout (``x_min`` / ``y_min`` / ``cell_size_m``
            / ``grid_shape``) for the active block or city aggregate.
        view_corners_xy: the upstream ``[FL, FR, BR, BL]`` world corners
            of the crop (``Observation.ortho_view_corners_xy``).
        fids_to_render: ``cityref_<id>`` strings to draw. The runtime
            union (target + every leaf's ``objects_to_mask``) lands
            here; ids that resolve to no feature row are silently
            skipped (a single ``unresolved_prior_fid`` log line is the
            caller's responsibility).
        target_fid: optional ``cityref_<id>`` whose row gets
            ``is_target=True`` and a ``TARGET `` label prefix.

    Returns:
        ``(prior_polys, cityref_table)``:

        - ``prior_polys`` is a list of ``{cityref_id, fid, short_id,
          class_name, name, world_xy, pixel_centroid, mask, label,
          is_target}`` dicts; ``mask`` is a ``(H, W)`` bool array
          (resolution-matched to ``rgb_shape``).
        - ``cityref_table`` mirrors the rows produced by
          the legacy one-shot renderer (no ``mask``
          field; ``n_hit_cells`` / ``n_hit_pixels`` /
          ``ray_length_m_mean`` zeroed for parity with the perspective
          path) so the examiner's text-table renderer is unchanged.
    """
    img_h, img_w = int(rgb_shape[0]), int(rgb_shape[1])

    src = np.array(
        [(float(c[0]), float(c[1])) for c in view_corners_xy], dtype=np.float32
    )
    dst = np.array(
        [(0, 0), (img_w - 1, 0), (img_w - 1, img_h - 1), (0, img_h - 1)],
        dtype=np.float32,
    )
    world_to_px = cv2.getPerspectiveTransform(src, dst)

    cs = float(bounds.cell_size_m)
    wanted: set[str] = {str(f).strip() for f in (fids_to_render or []) if f}

    prior_polys: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []

    for class_name, feats in features.items():
        for feat in feats:
            cid = feat.get("cityref_id")
            if cid is None:
                continue
            fid = f"cityref_{cid}"
            if fid not in wanted:
                continue
            cr = feat.get("centroid_row")
            cc = feat.get("centroid_col")
            if cr is None or cc is None:
                continue
            wx = bounds.x_min + (float(cc) + 0.5) * cs
            wy = bounds.y_min + (float(cr) + 0.5) * cs
            # Pixel centroid from the world centroid through the homography.
            denom = world_to_px[2, 0] * wx + world_to_px[2, 1] * wy + world_to_px[2, 2]
            if denom == 0:
                continue
            cx_pix = (
                world_to_px[0, 0] * wx + world_to_px[0, 1] * wy + world_to_px[0, 2]
            ) / denom
            cy_pix = (
                world_to_px[1, 0] * wx + world_to_px[1, 1] * wy + world_to_px[1, 2]
            ) / denom
            mask = _rasterize_cells_to_mask(
                feat.get("cells") or [], bounds, world_to_px, img_h, img_w
            )
            if not mask.any():
                # The polygon projects entirely outside the view square;
                # skip both the overlay and the text row.
                continue
            # Prefer the mask's pixel centroid for label placement so the
            # text lands inside the visible portion when the polygon is
            # clipped at the frame edge.
            ys, xs = np.where(mask)
            cx_label = int(xs.mean())
            cy_label = int(ys.mean())
            is_target = fid == target_fid
            short_id = f"C{cid}"
            name = feat.get("name") or ""
            # cv2.putText with FONT_HERSHEY_SIMPLEX cannot render the
            # Unicode middle dot; use a plain space separator instead.
            name_suffix = f" {name}" if name else ""
            label_text = f"{short_id}{name_suffix}"
            if is_target:
                label_text = f"TARGET {label_text}"
            row: dict[str, Any] = {
                "cityref_id": cid,
                "fid": fid,
                "short_id": short_id,
                "class_name": class_name,
                "name": feat.get("name"),
                "world_xy": (wx, wy),
                "pixel_centroid": (cx_label, cy_label),
                "n_hit_cells": 0,
                "n_hit_pixels": 0,
                "ray_length_m_mean": None,
                "is_target_anchor": is_target,
            }
            poly: dict[str, Any] = dict(row)
            poly["mask"] = mask
            poly["label"] = label_text
            poly["is_target"] = is_target
            prior_polys.append(poly)
            table.append(row)

    # Deterministic ordering: target first, then short_id ascending. The
    # renderer draws polygons in list order, so the target's fill +
    # outline land first and any later overlap respects its presence.
    prior_polys.sort(key=lambda p: (not p["is_target"], p["short_id"]))
    table.sort(key=lambda r: (not r["is_target_anchor"], r["short_id"]))
    return prior_polys, table
