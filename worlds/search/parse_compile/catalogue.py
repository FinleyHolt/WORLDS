"""In-memory feature catalogue assembly.

Merges a CityNav/OSM prior tier with tiled SAM detections into the
production-shaped feature catalogue (LayerStore/PaintingExecutor format).
The compiler calls ``assemble`` per reasoner with that reasoner's own
SAM detections; the file-based ``benchmark.citynav.catalogue_builder.build_workdir``
is a thin wrapper that loads SAM masks and prior features off disk and
delegates the merge here.

The IoU-dedup, class-thresholds, and record schema are owned here.
``LayerStore`` expects each catalogue entry to carry ``cells: [[row, col], ...]``
in grid coordinates plus the metadata the reasoner subagents reason over
(centroid, bbox, principal direction, sam_label, source_tier).
"""

from __future__ import annotations

import time

import numpy as np

from worlds.search.io.timing import Timer


_CLASS_ALIASES: dict[str, str] = {
    "parking_lot": "parking",
    "parking_lots": "parking",
    "trees": "vegetation",
    "tree": "vegetation",
    "buildings": "building",
    "cars": "car",
    "vehicle": "car",
    "vehicles": "car",
    "roads": "road",
    "walls": "wall",
}

# Head nouns we recognise for color/visual-modifier stripping.
# Color- or size-prefixed SAM concepts get their class normalised to
# the head noun so the IoU dedup can still match against the OSM
# prior (which doesn't carry color in the class name).
_HEAD_NOUNS: tuple[str, ...] = (
    "car",
    "truck",
    "van",
    "bus",
    "vehicle",
    "sedan",
    "suv",
    "building",
    "house",
    "shed",
    "warehouse",
    "tower",
    "tree",
    "bush",
    "container",
    "sign",
    "tarp",
    "boat",
    "tent",
    "roof",
    "road",
    "wall",
    "parking",
    "fence",
)


def _strip_visual_modifiers(canonical: str) -> str:
    """Reduce color-prefixed compound labels to the head noun for class matching."""
    parts = canonical.split("_")
    if len(parts) <= 1:
        return canonical
    if parts[-1] in _HEAD_NOUNS:
        return parts[-1]
    return canonical


def _normalise_class(label: str) -> str:
    """Map SAM concept text to an ObjectGraph class label.

    Lowercased, spaces -> underscores, alias-mapped onto the prebake
    class vocabulary (CityRefer/SensatUrban: building, car, parking,
    road, vegetation, wall, ...), then visual-modifier stripped so a
    color-prefixed compound label classes the same as its head noun
    for IoU matching against OSM polygons.
    """
    canonical = label.strip().lower().replace(" ", "_")
    canonical = _CLASS_ALIASES.get(canonical, canonical)
    return _strip_visual_modifiers(canonical)


def project_pixel_mask_to_grid(
    pixel_mask: np.ndarray,
    pixel_to_world: list,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    grid_shape: tuple[int, int],
    *,
    pixel_bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Project a pixel-space boolean mask into the world grid.

    ``pixel_bbox`` is the inclusive ``(r0, c0, r1, c1)`` tight bounding box
    of the True pixels (as produced by SAM 3.1 in ``pixel_bbox_rcrc``).
    When supplied we run ``np.where`` over the bbox crop only, which on
    typical CityNav tiles is ~1000x cheaper per detection than scanning
    the full 4160x4160 frame. Output is identical: every True pixel is
    inside the bbox by construction.
    """
    cx, cy, gw, gh, h_px, w_px = pixel_to_world
    x_min, y_min, _x_max, _y_max = bounds
    H, W = grid_shape
    if pixel_bbox is not None:
        r0, c0, r1, c1 = pixel_bbox
        expected_cropped_shape = (r1 - r0 + 1, c1 - c0 + 1)
        if pixel_mask.shape == expected_cropped_shape:
            rs_local, cs_local = np.where(pixel_mask)
        else:
            sub = pixel_mask[r0 : r1 + 1, c0 : c1 + 1]
            rs_local, cs_local = np.where(sub)
        rs = rs_local + r0
        cs = cs_local + c0
    else:
        rs, cs = np.where(pixel_mask)
    if rs.size == 0:
        return np.zeros((H, W), dtype=bool)
    x_world = cx + (cs - 0.5 * w_px) * (gw / w_px)
    y_world = cy - (rs - 0.5 * h_px) * (gh / h_px)
    gc = ((x_world - x_min) / cell_size_m).astype(np.int64)
    gr = ((y_world - y_min) / cell_size_m).astype(np.int64)
    valid = (gr >= 0) & (gr < H) & (gc >= 0) & (gc < W)
    out = np.zeros((H, W), dtype=bool)
    out[gr[valid], gc[valid]] = True
    return out


def grid_to_world_xy(
    gr: float,
    gc: float,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float]:
    x_min, y_min, _, _ = bounds
    return (
        float(x_min + (gc + 0.5) * cell_size_m),
        float(y_min + (gr + 0.5) * cell_size_m),
    )


def cells_to_mask(cells: list, grid_shape: tuple[int, int]) -> np.ndarray:
    H, W = grid_shape
    mask = np.zeros((H, W), dtype=bool)
    for rc in cells:
        r, c = int(rc[0]), int(rc[1])
        if 0 <= r < H and 0 <= c < W:
            mask[r, c] = True
    return mask


def principal_direction_xy(
    rs: np.ndarray, cs: np.ndarray
) -> tuple[float, float] | None:
    """PCA major axis as a unit ``(dx, dy)`` in world frame
    (X=east, Y=north). Helps the LLM reason over elongated features."""
    if rs.size < 4:
        return None
    pts = np.stack([cs.astype(np.float32), rs.astype(np.float32)], axis=1)
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = pts.T @ pts / max(len(pts) - 1, 1)
    if not np.isfinite(cov).all():
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[-1] <= 1e-6:
        return None
    v = eigvecs[:, -1]
    n = float(np.linalg.norm(v))
    if n <= 0:
        return None
    return float(v[0] / n), float(v[1] / n)


def _build_record(
    feature_id: str,
    name: str | None,
    class_name: str,
    source_tier: str,
    cells_rs: np.ndarray,
    cells_cs: np.ndarray,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    tags: dict,
    matched_prebake_id: str | None,
) -> dict:
    cr, cc = float(cells_rs.mean()), float(cells_cs.mean())
    x, y = grid_to_world_xy(cr, cc, bounds, cell_size_m)
    principal = principal_direction_xy(cells_rs, cells_cs)
    return {
        "feature_id": feature_id,
        "name": name,
        "class_name": class_name,
        "source_tier": source_tier,
        "centroid_world_xy": [x, y],
        "centroid_grid_rc": [int(round(cr)), int(round(cc))],
        "cell_count": int(cells_rs.size),
        "bbox_grid": [
            int(cells_rs.min()),
            int(cells_cs.min()),
            int(cells_rs.max()),
            int(cells_cs.max()),
        ],
        "principal_direction_xy": list(principal) if principal else None,
        "tags": tags,
        "matched_prebake_id": matched_prebake_id,
        "cells": [
            [int(r), int(c)] for r, c in zip(cells_rs.tolist(), cells_cs.tolist())
        ],
    }


def build_prior_records(
    priors_raw: dict,
    grid_shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
) -> list[dict]:
    with Timer("catalogue.build_prior_records") as t:
        out: list[dict] = []
        n_classes = 0
        n_items = 0
        for cls, items in priors_raw.items():
            n_classes += 1
            canonical = _normalise_class(cls)
            for i, item in enumerate(items):
                n_items += 1
                cells = item.get("cells") or []
                if not cells:
                    continue
                mask = cells_to_mask(cells, grid_shape)
                if not mask.any():
                    continue
                rs, cs = np.where(mask)
                tags = {"source_tier": "osm_prebake"}
                if item.get("cityref_id") is not None:
                    tags["cityref_id"] = str(item["cityref_id"])
                if item.get("object_type"):
                    tags["object_type"] = str(item["object_type"])
                out.append(
                    _build_record(
                        feature_id=f"osm_{canonical}_{i}",
                        name=item.get("name") or None,
                        class_name=canonical,
                        source_tier="osm_prebake",
                        cells_rs=rs,
                        cells_cs=cs,
                        bounds=bounds,
                        cell_size_m=cell_size_m,
                        tags=tags,
                        matched_prebake_id=None,
                    )
                )
        t["n_classes"] = n_classes
        t["n_items"] = n_items
        t["n_records"] = len(out)
    return out


# Small classes (cars, street furniture) have such tiny footprints that
# tile-edge SAM masks miss the OSM prior by a cell or two and IoU
# collapses. For those classes we either lower the IoU bar or fall
# back to centroid-distance dedup; large surface classes keep the
# stricter IoU because false-merges between adjacent buildings would
# be more harmful than under-merges.
_CLASS_IOU_THRESHOLDS: dict[str, float] = {
    "car": 0.15,
    "street_furniture": 0.15,
    "bike": 0.15,
    "person": 0.15,
}
_CLASS_CENTROID_FALLBACK_CELLS: dict[str, float] = {
    "car": 1.5,
    "street_furniture": 1.5,
    "bike": 1.5,
    "person": 1.5,
}


def _centroid_distance_cells(
    sam_cells: set[tuple[int, int]],
    prior_cells_iter,
) -> float:
    if not sam_cells:
        return float("inf")
    s_rs = [c[0] for c in sam_cells]
    s_cs = [c[1] for c in sam_cells]
    s_cr = sum(s_rs) / len(s_rs)
    s_cc = sum(s_cs) / len(s_cs)
    p_rs = [c[0] for c in prior_cells_iter]
    p_cs = [c[1] for c in prior_cells_iter]
    if not p_rs:
        return float("inf")
    p_cr = sum(p_rs) / len(p_rs)
    p_cc = sum(p_cs) / len(p_cs)
    return ((p_cr - s_cr) ** 2 + (p_cc - s_cc) ** 2) ** 0.5


def build_sam_records(
    detections: list[dict],
    pixel_masks: list[np.ndarray],
    pixel_to_world: list,
    grid_shape: tuple[int, int],
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    priors: list[dict],
    iou_threshold: float = 0.5,
) -> list[dict]:
    with Timer("catalogue.build_sam_records") as t:
        priors_by_class: dict[str, list[dict]] = {}
        for p in priors:
            priors_by_class.setdefault(p["class_name"], []).append(p)

        project_s = 0.0
        sam_cells_s = 0.0
        prior_cells_s = 0.0
        iou_set_s = 0.0
        centroid_s = 0.0
        n_inner_iter = 0

        out: list[dict] = []
        for det, pmask in zip(detections, pixel_masks):
            cls = _normalise_class(det["label"])
            _t0 = time.perf_counter()
            _bbox = det.get("pixel_bbox_rcrc")
            gmask = project_pixel_mask_to_grid(
                pmask,
                pixel_to_world,
                bounds,
                cell_size_m,
                grid_shape,
                pixel_bbox=tuple(_bbox) if _bbox else None,
            )
            project_s += time.perf_counter() - _t0
            if not gmask.any():
                continue
            rs, cs = np.where(gmask)
            _t0 = time.perf_counter()
            sam_cells = set(map(tuple, np.argwhere(gmask).tolist()))
            sam_cells_s += time.perf_counter() - _t0

            cls_threshold = _CLASS_IOU_THRESHOLDS.get(cls, iou_threshold)
            centroid_fallback = _CLASS_CENTROID_FALLBACK_CELLS.get(cls)

            matched_id: str | None = None
            best_iou = 0.0
            best_dist = float("inf")
            for prior in priors_by_class.get(cls, []):
                n_inner_iter += 1
                _t0 = time.perf_counter()
                prior_cells = set(map(tuple, prior["cells"]))
                prior_cells_s += time.perf_counter() - _t0
                _t0 = time.perf_counter()
                inter = len(sam_cells & prior_cells)
                union = len(sam_cells | prior_cells)
                iou_set_s += time.perf_counter() - _t0
                ratio = inter / union if union else 0.0
                if ratio > best_iou:
                    best_iou = ratio
                    matched_id = prior["feature_id"]
                if centroid_fallback is not None and (
                    matched_id is None or best_iou < cls_threshold
                ):
                    _t0 = time.perf_counter()
                    d = _centroid_distance_cells(sam_cells, prior_cells)
                    centroid_s += time.perf_counter() - _t0
                    if d < best_dist and d <= centroid_fallback:
                        best_dist = d
                        if best_iou < cls_threshold:
                            matched_id = prior["feature_id"]
            if best_iou < cls_threshold and best_dist > (
                centroid_fallback or float("inf")
            ):
                matched_id = None

            prior_name = None
            if matched_id is not None:
                for prior in priors_by_class.get(cls, []):
                    if prior["feature_id"] == matched_id:
                        prior_name = prior.get("name")
                        break

            tags = {
                "source_tier": "sam_prebake",
                "sam_label": det["label"],
                "sam_score": f"{det['score']:.3f}",
                "sam_object_id": str(int(det["object_id"])),
            }
            if matched_id is not None:
                tags["matched_prior_class"] = cls

            out.append(
                _build_record(
                    feature_id=f"sam_{cls}_{int(det['object_id'])}",
                    name=prior_name,
                    class_name=cls,
                    source_tier="sam_prebake",
                    cells_rs=rs,
                    cells_cs=cs,
                    bounds=bounds,
                    cell_size_m=cell_size_m,
                    tags=tags,
                    matched_prebake_id=matched_id,
                )
            )
        t["n_detections"] = len(detections)
        t["n_priors"] = len(priors)
        t["n_inner_iter"] = n_inner_iter
        t["project_s"] = project_s
        t["sam_cells_s"] = sam_cells_s
        t["prior_cells_s"] = prior_cells_s
        t["iou_set_s"] = iou_set_s
        t["centroid_s"] = centroid_s
    return out


def assemble(
    *,
    detections: list[dict],
    pixel_masks: list[np.ndarray],
    pixel_to_world: list,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    grid_shape: tuple[int, int],
    priors_raw: dict | None = None,
    iou_threshold: float = 0.5,
) -> dict:
    """Merge the prior tier (raw class -> items dict) with tiled SAM
    detections into a production-shaped feature catalogue.

    ``detections`` and ``pixel_masks`` come from
    ``perception.sam_tile.segment_tiled`` (in-memory) or
    ``benchmark.citynav.catalogue_builder.load_sam_masks`` (file-based).
    ``priors_raw`` is the JSON CityNav OSM prior, keyed by class name;
    pass ``None`` for SAM-only catalogues.
    """
    with Timer("catalogue.assemble") as t:
        priors_records: list[dict] = []
        if priors_raw is not None:
            priors_records = build_prior_records(
                priors_raw,
                grid_shape,
                bounds,
                cell_size_m,
            )

        sam_records = build_sam_records(
            detections,
            pixel_masks,
            pixel_to_world,
            grid_shape,
            bounds,
            cell_size_m,
            priors_records,
            iou_threshold=iou_threshold,
        )
        n_matched = sum(1 for r in sam_records if r["matched_prebake_id"])
        features = priors_records + sam_records
        t["n_priors"] = len(priors_records)
        t["n_sam"] = len(sam_records)
        t["n_features"] = len(features)
    return {
        "schema_version": "feature_catalogue/v1",
        "grid_shape": list(grid_shape),
        "bounds_world_xy": list(bounds),
        "cell_size_m": cell_size_m,
        "n_features": len(features),
        "n_priors": len(priors_records),
        "n_sam": len(sam_records),
        "n_sam_matched_to_prior": n_matched,
        "features": features,
    }
