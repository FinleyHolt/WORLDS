"""Reasoner report builders for the dashboard.

Pure projection helpers (no LLM calls) that convert a finalised
reasoner plus its grader verdict into the on-disk dossier the SPA
reads under ``compile/turn_<NNNN>/dashboard_reports/h<i>.json``.

Surface:

  - ``load_cityrefer_contours`` — high-fidelity world polygons per
    annotated object for the active map.
  - ``load_depth_pixel_outlines`` / ``load_sam_pixel_outlines`` —
    per-feature edge polygons for the dashboard's outline overlay.
  - ``build_reasoner_report`` — per-reasoner dossier (target +
    anchors + open questions + candidate panel + contour pointers).

The module kept its historical ``scout_briefer.py`` filename because
every existing import path inside ``compiler.py`` references it;
renaming would churn unrelated call sites without adding clarity.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger("worlds.search.parse_compile.scout_briefer")


# ---------------------------------------------------------------------------
# Reasoner-report builder (no LLM)
# ---------------------------------------------------------------------------


def load_cityrefer_contours(
    map_name: str | None,
    objects_json_path: Path | None = None,
) -> dict[str, list[list[float]]]:
    """Return ``{cityref_<id>: contour}`` for one CityRefer map.

    CityRefer ships each annotated building / object with a
    high-fidelity world-frame polygon (``objects.json:<map>.<id>.contour``)
    that predates the raster bake. We surface it so the dashboard can
    draw the actual building outline instead of the grid-cell
    approximation.

    ``objects_json_path`` is supplied by the caller (a benchmark
    adapter) so this module never imports the dataset layer. Returns
    ``{}`` when it is None, the file is absent (CI / unit tests), or
    ``map_name`` is None. Empty dict makes downstream callers a no-op —
    they fall back to the grid-cell raster.
    """
    if not map_name or objects_json_path is None:
        return {}
    if not objects_json_path.is_file():
        return {}
    try:
        data = json.loads(objects_json_path.read_text())
    except (OSError, ValueError):
        return {}
    block = data.get(map_name) if isinstance(data, dict) else None
    if not isinstance(block, dict):
        return {}
    out: dict[str, list[list[float]]] = {}
    for oid, obj in block.items():
        if not isinstance(obj, dict):
            continue
        contour = obj.get("contour")
        if not isinstance(contour, list) or not contour:
            continue
        poly: list[list[float]] = []
        for pt in contour:
            try:
                poly.append([float(pt[0]), float(pt[1])])
            except (TypeError, ValueError, IndexError):
                continue
        if len(poly) >= 3:
            out[f"cityref_{oid}"] = poly
    return out


def _entry_cells(entry: dict | None) -> list[list[int]]:
    if not isinstance(entry, dict):
        return []
    feat = entry.get("feature") if isinstance(entry, dict) else None
    src = feat if isinstance(feat, dict) else entry
    cells = src.get("cells") if isinstance(src, dict) else None
    if not cells:
        return []
    out: list[list[int]] = []
    for c in cells:
        try:
            out.append([int(c[0]), int(c[1])])
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _entry_category(entry: dict | None) -> str:
    if not isinstance(entry, dict):
        return ""
    cat = entry.get("category")
    if isinstance(cat, str):
        return cat.strip().lower()
    return ""


# ---------------------------------------------------------------------------
# SAM pixel-outline extraction
# ---------------------------------------------------------------------------


def _project_pre_seg_cells(
    bbox: tuple[int, int, int, int],
    mask_local: np.ndarray,
    satellite_view: object,
    cell_size_m: float,
) -> set[tuple[int, int]]:
    """Return the set of (row, col) belief-grid cells covered by one
    pre_segmented mask. Skips the H×W canvas allocation and returns the
    unique cell set directly so the caller can compute set-Jaccard
    against the runtime graph's stored cells.
    """
    if getattr(satellite_view, "source", None) != "ply":
        return set()
    p2w = getattr(satellite_view, "pixel_to_world", None)
    bounds = getattr(satellite_view, "bounds", None)
    grid_shape = getattr(satellite_view, "grid_shape", None)
    if p2w is None or bounds is None or grid_shape is None:
        return set()
    r0, c0 = bbox[0], bbox[1]
    rows_loc, cols_loc = np.where(mask_local)
    if rows_loc.size == 0:
        return set()
    centre_x, centre_y, gw, gh, h_px, w_px = (float(v) for v in p2w.tolist())
    if w_px <= 0 or h_px <= 0:
        return set()
    abs_r = rows_loc.astype(np.float64) + float(r0)
    abs_c = cols_loc.astype(np.float64) + float(c0)
    xs = centre_x + (abs_c - 0.5 * w_px) * (gw / w_px)
    ys = centre_y - (abs_r - 0.5 * h_px) * (gh / h_px)
    gcs = ((xs - bounds.x_min) / cell_size_m).astype(np.int64)
    grs = ((ys - bounds.y_min) / cell_size_m).astype(np.int64)
    H, W = int(grid_shape[0]), int(grid_shape[1])
    valid = (grs >= 0) & (grs < H) & (gcs >= 0) & (gcs < W)
    if not valid.any():
        return set()
    return set(zip(grs[valid].tolist(), gcs[valid].tolist()))


def _extract_pixel_edges(
    mask_local: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> list[list[list[int]]]:
    """Walk the 4-neighbour boundary of a bbox-local binary mask at
    pixel resolution and emit a flat list of edge pairs
    ``[[[x_a, y_a], [x_b, y_b]], ...]`` in **global satellite pixel
    coords** (pixel x = column, pixel y = row). Each edge is a 1-pixel
    side of a True pixel whose 4-neighbour is False or out of bounds —
    the same "edge of in-set with no in-set neighbour" rule
    ``BeliefMaps.outlinePathFromCells`` uses, ported to pixels.
    """
    if mask_local.size == 0:
        return []
    mask = mask_local.astype(bool)
    if not mask.any():
        return []
    r0, c0 = bbox[0], bbox[1]
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    top = mask & ~padded[:-2, 1:-1]
    bot = mask & ~padded[2:, 1:-1]
    lft = mask & ~padded[1:-1, :-2]
    rgt = mask & ~padded[1:-1, 2:]
    edges: list[list[list[int]]] = []
    rs_t, cs_t = np.where(top)
    for r, c in zip(rs_t.tolist(), cs_t.tolist()):
        cc = int(c + c0)
        rr = int(r + r0)
        edges.append([[cc, rr], [cc + 1, rr]])
    rs_b, cs_b = np.where(bot)
    for r, c in zip(rs_b.tolist(), cs_b.tolist()):
        cc = int(c + c0)
        rr = int(r + r0)
        edges.append([[cc, rr + 1], [cc + 1, rr + 1]])
    rs_l, cs_l = np.where(lft)
    for r, c in zip(rs_l.tolist(), cs_l.tolist()):
        cc = int(c + c0)
        rr = int(r + r0)
        edges.append([[cc, rr], [cc, rr + 1]])
    rs_r, cs_r = np.where(rgt)
    for r, c in zip(rs_r.tolist(), cs_r.tolist()):
        cc = int(c + c0)
        rr = int(r + r0)
        edges.append([[cc + 1, rr], [cc + 1, rr + 1]])
    return edges


def load_depth_pixel_outlines(
    runtime_graph: object | None,
    satellite_view: object | None,
) -> dict[str, list[list[list[int]]]]:
    """Return ``{detected_<N>: [[[x0,y0],[x1,y1]], ...]}`` — pixel-edge
    boundary segments per ``detected_<N>`` from the most recent
    depth-projected per-frame mask.

    The engine accumulates per-detection world (x, y) clouds onto
    ``runtime_graph._detected_world_clouds`` after every per-frame SAM
    upsert. Each cloud is an ``(N, 2)`` float32 array of valid mask
    pixels re-projected through depth + pose + sensor — the same path
    the sensor view renders against, so the resulting outline lands at
    the location the drone *actually* observed the object.

    This helper converts each world cloud to satellite pixel coords
    via the satellite view's ``pixel_to_world`` inverse, then traces
    the 4-neighbour pixel boundary of the bitmap. Output shape matches
    ``load_sam_pixel_outlines`` so the briefing report and the
    frontend can treat the two outline kinds interchangeably.

    Returns ``{}`` on any failure (no graph, no satellite view, no
    clouds) so callers fall through to the pre-flight SAM outline.
    """
    if runtime_graph is None or satellite_view is None:
        return {}
    clouds = runtime_graph.__dict__.get("_detected_world_clouds")
    if not isinstance(clouds, dict) or not clouds:
        return {}
    if getattr(satellite_view, "source", None) != "ply":
        return {}
    # ``satellite_view`` is opaque at the protocol layer so worlds.search
    # stays CityNav-agnostic; the projector is a bound method on the
    # benchmark's SatelliteView, resolved by name (no dataset import).
    project: Callable[..., tuple] | None = getattr(
        satellite_view, "world_xy_to_pixel", None
    )
    if not callable(project):
        return {}
    pixel_shape = getattr(satellite_view, "pixel_shape", None)
    if pixel_shape is None:
        return {}
    img_h, img_w = int(pixel_shape[0]), int(pixel_shape[1])
    if img_h <= 0 or img_w <= 0:
        return {}
    out: dict[str, list[list[list[int]]]] = {}
    for fid, cloud in clouds.items():
        if not isinstance(fid, str) or not fid.startswith("detected_"):
            continue
        arr = np.asarray(cloud, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
            continue
        try:
            rows_f, cols_f = project(arr[:, 0], arr[:, 1])
        except (ValueError, AttributeError):
            continue
        rows_i = np.round(rows_f).astype(np.int64)
        cols_i = np.round(cols_f).astype(np.int64)
        valid = (rows_i >= 0) & (rows_i < img_h) & (cols_i >= 0) & (cols_i < img_w)
        if not valid.any():
            continue
        pts = np.stack([rows_i[valid], cols_i[valid]], axis=1)
        pts = np.unique(pts, axis=0)
        # Rasterise into a tight-bbox bitmap and run the standard
        # 4-neighbour edge emit (same algorithm BeliefMaps uses for
        # cells). Keeps the boundary list size proportional to the
        # perimeter, not the mask area.
        r_min, c_min = int(pts[:, 0].min()), int(pts[:, 1].min())
        r_max, c_max = int(pts[:, 0].max()), int(pts[:, 1].max())
        bitmap = np.zeros((r_max - r_min + 1, c_max - c_min + 1), dtype=bool)
        bitmap[pts[:, 0] - r_min, pts[:, 1] - c_min] = True
        edges = _extract_pixel_edges(bitmap, (r_min, c_min, r_max, c_max))
        if edges:
            out[fid] = edges
    if out:
        log.info(
            "Depth pixel outlines: %d detected_<N> nodes (out of %d clouds)",
            len(out),
            len(clouds),
        )
    return out


def load_sam_pixel_outlines(
    turn_dir: Path,
    feature_index: dict[str, dict] | None,
    satellite_view: object | None,
    cell_size_m: float,
    *,
    jaccard_threshold: float = 0.3,
) -> dict[str, list[list[list[int]]]]:
    """Return ``{detected_<N>: [[[x0,y0],[x1,y1]], ...]}`` — pixel-edge
    boundary segments per matched SAM detection.

    For each pre-segmented entry in ``<turn_dir>/pre_segmented.npz``,
    project its mask cells onto the belief grid the same way the union
    ingest path does (``project_ply_coords_to_grid``) and find the
    same-class ``detected_<N>`` in ``feature_index`` whose stored
    ``feature.cells`` have the highest cell-set Jaccard. One
    ``detected_<N>`` maps to at most one pre-seg entry.

    Returns ``{}`` on any failure (no file, no satellite view, no
    matches above threshold) so the caller can fall through to grid-
    cell outlines.
    """
    if not feature_index or satellite_view is None:
        return {}
    npz_path = Path(turn_dir) / "pre_segmented.npz"
    if not npz_path.is_file():
        return {}
    try:
        with np.load(npz_path, allow_pickle=True) as arrs:
            concepts = [str(c) for c in arrs["concepts"].tolist()]
            offsets = arrs["concept_offsets"].astype(int).tolist()
            labels = [str(la) for la in arrs["labels"].tolist()]
            bboxes = arrs["bboxes"].astype(int)
            mask_lengths = arrs["mask_lengths"].astype(int).tolist()
            mask_shapes = arrs["mask_shapes"].astype(int)
            packed = arrs["masks_packed"].astype(np.uint8)
    except (OSError, KeyError, ValueError):
        log.exception("failed to read %s for SAM pixel outlines", npz_path)
        return {}

    entries: list[dict] = []
    cursor = 0
    for ci, concept in enumerate(concepts):
        start = offsets[ci]
        end = offsets[ci + 1]
        for di in range(start, end):
            mlen = mask_lengths[di]
            blob = packed[cursor : cursor + mlen]
            cursor += mlen
            rows, cols = int(mask_shapes[di, 0]), int(mask_shapes[di, 1])
            if rows <= 0 or cols <= 0:
                continue
            unpacked = (
                np.unpackbits(blob)[: rows * cols].reshape(rows, cols).astype(bool)
            )
            r0, c0, r1, c1 = (int(v) for v in bboxes[di])
            raw_label = labels[di].strip().lower() if labels[di] else ""
            entries.append(
                {
                    "label": raw_label,
                    "concept": concept.strip().lower(),
                    "bbox": (r0, c0, r1, c1),
                    "mask": unpacked,
                }
            )
    for e in entries:
        e["cells"] = _project_pre_seg_cells(
            e["bbox"], e["mask"], satellite_view, cell_size_m
        )

    out: dict[str, list[list[list[int]]]] = {}
    skipped_low_jac = 0
    matched = 0
    for fid, entry in feature_index.items():
        if not isinstance(fid, str) or not fid.startswith("detected_"):
            continue
        cat = _entry_category(entry)
        if not cat:
            continue
        cells_list = _entry_cells(entry)
        if not cells_list:
            continue
        node_cells = {(int(r), int(c)) for r, c in cells_list}
        if not node_cells:
            continue
        best_idx: int | None = None
        best_jac = 0.0
        for idx, e in enumerate(entries):
            if cat != e["label"] and cat != e["concept"]:
                continue
            ec: set[tuple[int, int]] = e["cells"]
            if not ec:
                continue
            inter = len(node_cells & ec)
            if inter == 0:
                continue
            union = len(node_cells | ec)
            if union == 0:
                continue
            jac = inter / union
            if jac > best_jac:
                best_jac = jac
                best_idx = idx
        if best_idx is None:
            continue
        if best_jac < jaccard_threshold:
            skipped_low_jac += 1
            continue
        chosen = entries[best_idx]
        edges = _extract_pixel_edges(chosen["mask"], chosen["bbox"])
        if edges:
            out[fid] = edges
            matched += 1

    if entries:
        log.info(
            "SAM pixel outlines: matched=%d, low_jaccard=%d (entries=%d, "
            "feature_index=%d)",
            matched,
            skipped_low_jac,
            len(entries),
            len(feature_index),
        )
    return out


def build_reasoner_report(
    reasoner: dict,
    feature_index: dict | None = None,
    cityrefer_contours: dict[str, list[list[float]]] | None = None,
    sam_outlines: dict[str, list[list[list[int]]]] | None = None,
    depth_outlines: dict[str, list[list[list[int]]]] | None = None,
) -> dict:
    """Project a finalised reasoner dict into a compact report.

    Fields:
      * reasoner_id
      * scorer_regime  — 'resolved' | 'unresolved'
      * target_committed_to — {kind, id, mass_share_estimate, reasoning}
      * found_anchors  — list of {name, feature_id, evidence_kind, reason}
      * open_questions — list of {concept, look_for, priority}
    """
    rid = reasoner.get("reasoner_id")
    receipt = reasoner.get("stage2_receipt") or {}
    program = reasoner.get("program") or {}
    layers = program.get("layers") or []

    # Target binding: prefer the receipt's resolved target. Fall back
    # to the regime label when the binding is unresolved. With
    # multi-candidate resolved bindings, the target carries the full
    # candidates list — the runtime scout disambiguates them across
    # frames as perception accumulates.
    target = None
    target_binding_name: str | None = None
    target_candidate_fids: set[str] = set()
    for b in receipt.get("bindings") or []:
        if not isinstance(b, dict):
            continue
        if b.get("status") != "resolved":
            continue
        candidates = b.get("candidates") or []
        if not isinstance(candidates, list) or not candidates:
            continue
        # The target binding is the one whose name's candidates appear
        # as target-role layer sources in the render spec.
        binding_fids = [
            c.get("feature_id")
            for c in candidates
            if isinstance(c, dict) and isinstance(c.get("feature_id"), str)
        ]
        if not binding_fids:
            continue
        binding_hit = False
        for fid in binding_fids:
            for layer in layers:
                if (
                    isinstance(layer, dict)
                    and layer.get("role") == "target"
                    and isinstance(layer.get("source"), str)
                    and fid in layer["source"]
                ):
                    binding_hit = True
                    break
            if binding_hit:
                break
        if not binding_hit:
            continue
        # Carry candidates in the reasoner agent's order: index 0 is
        # its best, so the runtime tries that candidate first.
        normalised: list[dict] = []
        for c in candidates:
            if not isinstance(c, dict):
                continue
            fid = c.get("feature_id")
            if not isinstance(fid, str) or not fid.strip():
                continue
            normalised.append(
                {
                    "feature_id": fid.strip(),
                    "reason": (
                        c.get("reason") if isinstance(c.get("reason"), str) else ""
                    ),
                    "co_equal_with_prev": bool(c.get("co_equal_with_prev", False)),
                }
            )
        target_binding_name = b.get("name") if isinstance(b.get("name"), str) else None
        target_candidate_fids = {c["feature_id"] for c in normalised}
        if len(normalised) == 1:
            target = {
                "kind": "single_mask",
                "feature_id": normalised[0]["feature_id"],
                "anchor_name": b.get("name"),
                "evidence_kind": b.get("evidence_kind"),
                "reasoning": b.get("reason"),
                "candidates": normalised,
            }
        else:
            target = {
                "kind": "multi_candidate",
                "feature_id": normalised[0]["feature_id"],
                "anchor_name": b.get("name"),
                "evidence_kind": b.get("evidence_kind"),
                "reasoning": b.get("reason"),
                "candidates": normalised,
                "n_candidates": len(normalised),
            }
        break

    if target is None:
        # Either unresolved (panel-style mixture) or class-prior fallback.
        panel = reasoner.get("candidate_panel") or []
        if panel:
            ranked = sorted(panel, key=lambda r: -float(r.get("prob") or 0.0))
            top = ranked[0]
            target = {
                "kind": "softmax_mixture",
                "top_mask_id": top.get("mask_id"),
                "top_prob": float(top.get("prob") or 0.0),
                "n_candidates": len(panel),
                "reasoning": top.get("reasoning"),
            }
        else:
            scorer_regime = reasoner.get("scorer_regime") or "unresolved"
            target = {
                "kind": "class_prior",
                "scorer_regime": scorer_regime,
                "reasoning": (
                    "Stage 2 did not bind the target and no concept-union "
                    "masks of the target class were available."
                ),
            }

    # Found anchors: every resolved binding that's not the target. Each
    # multi-candidate anchor binding produces one entry per candidate
    # (the runtime scout sees them as separate anchor masks; the
    # SPA aggregates by name).
    found_anchors: list[dict] = []
    for b in receipt.get("bindings") or []:
        if not isinstance(b, dict):
            continue
        if b.get("status") != "resolved":
            continue
        if target_binding_name is not None and b.get("name") == target_binding_name:
            continue
        candidates = b.get("candidates") or []
        if not isinstance(candidates, list):
            continue
        for c in candidates:
            if not isinstance(c, dict):
                continue
            fid = c.get("feature_id")
            if not isinstance(fid, str) or not fid.strip():
                continue
            if fid in target_candidate_fids:
                continue
            found_anchors.append(
                {
                    "name": b.get("name"),
                    "feature_id": fid.strip(),
                    "evidence_kind": b.get("evidence_kind"),
                    "reason": b.get("reason"),
                }
            )

    # Open questions come directly from the receipt (reasoner-emitted).
    open_questions: list[dict] = []
    for q in receipt.get("open_questions") or []:
        if not isinstance(q, dict):
            continue
        concept = q.get("concept")
        if not isinstance(concept, str) or not concept.strip():
            continue
        open_questions.append(
            {
                "concept": concept.strip(),
                "look_for": str(q.get("look_for") or ""),
                "priority": str(q.get("priority") or "medium"),
            }
        )

    # If the reasoner didn't fill open_questions, infer from
    # unresolved_bindings as a fallback (better than empty).
    if not open_questions:
        for ub in receipt.get("bindings") or []:
            if not isinstance(ub, dict) or ub.get("status") != "unresolved":
                continue
            name = ub.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            open_questions.append(
                {
                    "concept": name.strip(),
                    "look_for": str(ub.get("reason") or ""),
                    "priority": "medium",
                }
            )

    # Pass through the candidate panel verbatim. Visualisation
    # consumers (SPA ReasonerBriefing panel) filter it themselves
    # for ``reasoner_referenced`` or above-noise-floor probability so
    # we don't drop signal here.
    candidate_panel = reasoner.get("candidate_panel") or []
    if not isinstance(candidate_panel, list):
        candidate_panel = []

    # Collect every target fid so the SPA can render an outline per
    # candidate. ``target_fids_for_viz`` keeps the candidate ordering
    # (the reasoner agent's ranking, best first) when the target
    # carries a candidates list; otherwise it's the single
    # ``feature_id`` for the single-mask / softmax-mixture /
    # class-prior cases.
    target_fids_for_viz: list[str] = []
    raw_candidates = target.get("candidates")
    if isinstance(raw_candidates, list):
        for c in raw_candidates:
            if isinstance(c, dict):
                fid = c.get("feature_id")
                if isinstance(fid, str) and fid.strip():
                    target_fids_for_viz.append(fid.strip())
    if not target_fids_for_viz and isinstance(target.get("feature_id"), str):
        target_fids_for_viz.append(str(target["feature_id"]).strip())

    # Attach cell coordinates per anchor and per target so the SPA can
    # render a colour-coded footprint overlay on the belief map.
    # Cells live in feature_index entries; pass None to skip (e.g.
    # when re-building reports from a checkpointed run without a
    # live feature_index).
    target_cells: list[list[int]] = []
    target_cells_by_id: dict[str, list[list[int]]] = {}
    if feature_index is not None:
        for fid in target_fids_for_viz:
            cells = _entry_cells(feature_index.get(fid))
            if cells:
                target_cells_by_id[fid] = cells
        if target_fids_for_viz:
            target_cells = target_cells_by_id.get(target_fids_for_viz[0], [])
    anchor_cells_by_id: dict[str, list[list[int]]] = {}
    if feature_index is not None:
        for a in found_anchors:
            fid = a.get("feature_id")
            if isinstance(fid, str):
                cells = _entry_cells(feature_index.get(fid))
                if cells:
                    anchor_cells_by_id[fid] = cells

    # Attach CityRefer world-frame contours for prebake anchors and
    # every prebake target candidate. Higher fidelity than the
    # grid-cell raster because it predates the bake — straight
    # polygons in world meters. The SPA converts world coords to
    # viewBox % using tile bounds.
    contours = cityrefer_contours or {}
    target_contour: list[list[float]] = []
    target_contour_by_id: dict[str, list[list[float]]] = {}
    for fid in target_fids_for_viz:
        if fid in contours:
            target_contour_by_id[fid] = list(contours[fid])
    if target_fids_for_viz:
        target_contour = list(target_contour_by_id.get(target_fids_for_viz[0]) or [])
    anchor_contour_by_id: dict[str, list[list[float]]] = {}
    for a in found_anchors:
        fid = a.get("feature_id")
        if isinstance(fid, str) and fid in contours:
            anchor_contour_by_id[fid] = list(contours[fid])

    # Attach SAM pixel-edge boundaries for matched detected_<N>
    # anchors and target candidates. Pixel-fidelity outline of the
    # underlying SAM mask; the SPA converts pixel coords to viewBox
    # % using image_dims.
    sam = sam_outlines or {}
    target_sam_outline: list[list[list[int]]] = []
    target_sam_outline_by_id: dict[str, list[list[list[int]]]] = {}
    for fid in target_fids_for_viz:
        if fid in sam:
            target_sam_outline_by_id[fid] = list(sam[fid])
    if target_fids_for_viz:
        target_sam_outline = list(
            target_sam_outline_by_id.get(target_fids_for_viz[0]) or []
        )
    anchor_sam_outline_by_id: dict[str, list[list[list[int]]]] = {}
    for a in found_anchors:
        fid = a.get("feature_id")
        if isinstance(fid, str) and fid in sam:
            anchor_sam_outline_by_id[fid] = list(sam[fid])

    # Depth-projected pixel outlines win over the pre-flight SAM
    # outline because they reflect the actual depth + pose + sensor
    # geometry of the drone's per-frame observation, not the
    # potentially mis-localised pre-flight satellite SAM mask.
    depth = depth_outlines or {}
    target_depth_outline: list[list[list[int]]] = []
    target_depth_outline_by_id: dict[str, list[list[list[int]]]] = {}
    for fid in target_fids_for_viz:
        if fid in depth:
            target_depth_outline_by_id[fid] = list(depth[fid])
    if target_fids_for_viz:
        target_depth_outline = list(
            target_depth_outline_by_id.get(target_fids_for_viz[0]) or []
        )
    anchor_depth_outline_by_id: dict[str, list[list[list[int]]]] = {}
    for a in found_anchors:
        fid = a.get("feature_id")
        if isinstance(fid, str) and fid in depth:
            anchor_depth_outline_by_id[fid] = list(depth[fid])

    report = {
        "reasoner_id": rid,
        "scorer_regime": reasoner.get("scorer_regime"),
        "target_committed_to": target,
        "target_cells": target_cells,
        "target_cells_by_id": target_cells_by_id,
        "target_contour": target_contour,
        "target_contour_by_id": target_contour_by_id,
        "target_sam_outline": target_sam_outline,
        "target_sam_outline_by_id": target_sam_outline_by_id,
        "target_depth_outline": target_depth_outline,
        "target_depth_outline_by_id": target_depth_outline_by_id,
        "found_anchors": found_anchors,
        "anchor_cells_by_id": anchor_cells_by_id,
        "anchor_contour_by_id": anchor_contour_by_id,
        "anchor_sam_outline_by_id": anchor_sam_outline_by_id,
        "anchor_depth_outline_by_id": anchor_depth_outline_by_id,
        "open_questions": open_questions,
        "candidate_panel": candidate_panel,
    }
    return report
