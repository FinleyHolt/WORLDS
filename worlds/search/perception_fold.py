"""Folding one stop's perception into the Structured World State.

Algorithm 1 line 8, "acquire observation; update G from perception", and
§III-B, Updates from perception: the segmenter's masks, already projected
into the map frame, enter the runtime graph. A detection seen again across
stops is merged into the runtime node it re-identifies (by its world
tracker id, else by footprint); an unmatched one becomes a new
``detected_<N>`` node; no detection is ever merged into a prior. Every
detection also lands one :class:`EvidenceItem` on the evidence log a
follow-on compile reads.

Two more things are read off the stop's frame here. Each prior the frame
covers gets the colour under its own map footprint
(:func:`read_prior_percepts`), so a map feature carries a percept without
any detection. And the stop's frames, view corners and per-node masks are
kept as its :class:`StopPerception`, which the Examiner's marked views and
the stop packet read until the stop is finalized.

Every function here runs with the loop's lock held by the caller
(``SearchLoop.update_perception``).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from worlds.search.loop_state import StopPerception
from worlds.search.protocol import EvidenceItem

log = logging.getLogger(__name__)

#: SAM 3.1 video masklet accumulator. Voxel unions per track persist until
#: the track is unseen for this many frames; then they are evicted so the
#: dict doesn't grow unbounded over a long episode.
ACCUMULATOR_MAX_AGE_FRAMES = 50


def fold_stop(
    state: Any,
    *,
    tracker: Any,
    shrink_on_miss: bool,
    step_idx: int,
    pose_xy: tuple[float, float],
    detections: list,
    projected_masks: dict[int, object],
    bounds_min: tuple[float, float],
    cell_size_m: float,
    sensor_frames_rgb: list[np.ndarray | None] | None,
    view_corners_by_wedge: list[tuple | None] | None,
) -> list[dict]:
    """Fold one stop's detections into the graph and record the stop's
    perception for its grading. Returns the per-step detections record (a
    serialisable shape)."""
    now = time.time()

    step_detections = upsert_detections(
        state,
        tracker=tracker,
        detections=detections,
        projected_masks=projected_masks,
        step=step_idx,
        now=now,
        bounds_min=bounds_min,
        cell_size_m=cell_size_m,
        shrink_on_miss=shrink_on_miss,
    )

    # Stash the per-wedge RGB frames + per-detection mask regions for
    # the VL examiner crop pipeline. The mapping keys on the
    # runtime-graph ``detected_<N>`` id so the Examiner can look up an
    # observation's mask by target_fid. ``_raw_to_detected`` is populated
    # by ``upsert_detections`` above; read it AFTER the upsert call.
    record = StopPerception(
        frames=list(sensor_frames_rgb) if sensor_frames_rgb else None,
        corners=list(view_corners_by_wedge) if view_corners_by_wedge else None,
        masks={},
    )
    if sensor_frames_rgb and view_corners_by_wedge:
        read_prior_percepts(
            getattr(state, "runtime_graph", None),
            frames=list(sensor_frames_rgb),
            corners=list(view_corners_by_wedge),
            bounds_min=bounds_min,
            cell_size_m=cell_size_m,
            now=now,
        )
    if sensor_frames_rgb is not None:
        record.masks.update(_masks_by_runtime_node(detections, state._raw_to_detected))
    state.perception_by_step[int(step_idx)] = record
    log.info(
        "perception update: step=%d detections=%d masks=%d at pose=(%.1f, %.1f)",
        int(step_idx),
        len(detections),
        len(record.masks),
        float(pose_xy[0]),
        float(pose_xy[1]),
    )
    return step_detections


def _masks_by_runtime_node(
    detections: list, raw_to_detected: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Each detection's pixel mask keyed by the runtime node it landed on,
    with the wedge that produced it and the SAM label it was segmented
    under."""
    masks: dict[str, dict[str, Any]] = {}
    for det in detections:
        mask_region = getattr(det, "mask", None)
        if mask_region is None:
            continue
        raw_id = detection_id(det)
        detected_id = raw_to_detected.get(raw_id)
        if detected_id is None:
            continue
        meta = getattr(det, "metadata", None) or {}
        wedge_idx = (
            int(meta.get("wedge_idx", 0)) if isinstance(meta, dict) else 0
        )
        masks[detected_id] = {
            "wedge_idx": wedge_idx,
            "mask": mask_region,
            "label": str(getattr(det, "label", "") or ""),
        }
    return masks


def grid_boxes_meet(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int
) -> bool:
    """Whether two ``(min_row, min_col, max_row, max_col)`` boxes meet once
    ``a`` is grown by ``margin`` cells on every side."""
    return not (
        a[2] + margin < b[0]
        or b[2] < a[0] - margin
        or a[3] + margin < b[1]
        or b[3] < a[1] - margin
    )


def read_prior_percepts(
    graph: Any,
    *,
    frames: list,
    corners: list,
    bounds_min: tuple[float, float],
    cell_size_m: float,
    now: float,
    max_priors: int = 300,
) -> int:
    """Read each in-view prior's colour off the pixels under its
    projected footprint, the same M6 extractor a detection gets, and
    fold it onto the prior (:func:`upsert_prior_percept`). Returns the
    number of priors touched.

    A prior's footprint is its mask-cache cells rasterised through
    :func:`worlds.perception.geolocate.footprint_region`; a prior with
    fewer set pixels than a fleck is skipped, and a large one is read
    downscaled so the read costs the same at any size. The map's own polygon is the
    region, so no detection is needed for a map feature to carry a
    colour, and nothing is ever matched.
    """
    from worlds.perception.examiner_view import MIN_VALID_MASK_PIXELS
    from worlds.perception.geolocate import footprint_region
    from worlds.perception.viz.color import color_from_mask_m6_bounded
    from worlds.sws.graph.mask_cache import get_mask_cache
    from worlds.sws.graph.runtime import upsert_prior_percept

    nodes = getattr(graph, "nodes", None) or {}
    cache = get_mask_cache(graph) if graph is not None else None
    if cache is None or not nodes:
        return 0
    touched = 0
    for frame, view in zip(frames, corners):
        if frame is None or view is None:
            continue
        rgb = np.asarray(frame)
        if rgb.ndim != 3:
            continue
        h, w = rgb.shape[:2]
        xs = [float(c[0]) for c in view]
        ys = [float(c[1]) for c in view]
        c0 = int((min(xs) - bounds_min[0]) / cell_size_m) - 1
        c1 = int((max(xs) - bounds_min[0]) / cell_size_m) + 1
        r0 = int((min(ys) - bounds_min[1]) / cell_size_m) - 1
        r1 = int((max(ys) - bounds_min[1]) / cell_size_m) + 1
        in_view = [
            fid
            for fid, node in nodes.items()
            if getattr(node, "provenance", "prebaked") == "prebaked"
            and getattr(node, "bbox", None) is not None
            and grid_boxes_meet(tuple(node.bbox), (r0, c0, r1, c1), 0)
        ][:max_priors]
        for fid in in_view:
            try:
                cells = cache.read_cells(fid)
            except KeyError:
                continue
            region = footprint_region(cells, bounds_min, cell_size_m, view, (h, w))
            if region is None or region.area < MIN_VALID_MASK_PIXELS:
                continue
            mix = color_from_mask_m6_bounded(rgb, region)
            if not mix:
                continue
            attrs = {
                "color": mix.get("color"),
                "color_conf": f"{float(mix.get('color_conf') or 0.0):.3f}",
                "color_shade": mix.get("color_shade"),
                "color_flag": mix.get("color_flag"),
            }
            if upsert_prior_percept(graph, fid, attrs, px=int(region.area), now=now):
                touched += 1
    return touched


def upsert_detections(
    state: Any,
    *,
    tracker: Any,
    detections: list,
    projected_masks: dict[int, object],
    step: int,
    now: float,
    bounds_min: tuple[float, float],
    cell_size_m: float,
    shrink_on_miss: bool,
) -> list[dict]:
    """Upsert one stop's detections into the runtime graph, log one
    evidence item each, and return the per-step detections record."""
    from worlds.sws.graph import upsert_detected, upsert_tracked_detected_batch

    s = state
    # World-space tracker: assign a STABLE cross-frame ``track_id``
    # ('wt_<n>') in place on each detection BEFORE the upsert, so
    # ``_find_track``'s primary exact-id match re-identifies the
    # object directly instead of relying on the per-frame world-IoU
    # fallback (which churns and folds thin diagonals together). Runs
    # on whatever detections arrive; it is situation-agnostic.
    tracker.update(detections)
    # Reset per-frame raw-id -> detected_<N> map. With the world
    # tracker on, the raw id is the stable 'wt_<n>'; this map is the
    # by-product ``fold_stop`` keys the stop's masks by.
    s._raw_to_detected = {}
    # Pass the raw SAM track id straight through to the world-state
    # upsert. ``_find_track`` falls back to world-bbox IoU when the
    # raw id has churned, so cross-frame re-ID is preserved without a
    # parallel canonical-UUID layer.
    tracked_by_idx: dict[int, str] = {
        i: detection_id(det)
        for i, det in enumerate(detections)
        if (det.metadata or {}).get("track_id")
    }
    evidence_by_idx: dict[int, EvidenceItem] = {
        i: _detection_to_evidence(det, now) for i, det in enumerate(detections)
    }

    upsert_ids: dict[int, str] = {}
    if projected_masks:
        batch_replaces, batch_index_map = _tracked_batch(
            s,
            detections=detections,
            projected_masks=projected_masks,
            tracked_by_idx=tracked_by_idx,
            evidence_by_idx=evidence_by_idx,
            step=step,
            now=now,
            bounds_min=bounds_min,
            cell_size_m=cell_size_m,
        )
        fids_out = upsert_tracked_detected_batch(
            s.runtime_graph,
            batch_replaces,
            shrink_on_miss=shrink_on_miss,
        )
        for src_i, fid in zip(batch_index_map, fids_out):
            upsert_ids[src_i] = fid
        s.runtime_graph.step_index = step
        s.runtime_graph.tau = now
        _evict_stale_track_voxels(s, current_frame=step)

    step_detections: list[dict] = []
    for i, det in enumerate(detections):
        ev = evidence_by_idx[i]
        if i in upsert_ids:
            upserted_id = upsert_ids[i]
        else:
            node = _detection_to_mapobject(det, bounds_min, cell_size_m, now)
            # Insurance: this else-branch is effectively dead in the
            # canonical gimbal config (the world tracker stamps a
            # track_id on every detection, so every det goes through
            # the batch above).
            upserted_id = upsert_detected(
                s.runtime_graph,
                node,
                now=now,
                step_index=step,
                evidence_id=ev.id,
            )
        # Per-frame raw_sam_id -> detected_<N> map: ``fold_stop`` reads it
        # to translate a raw SAM-id-bearing detection back to its
        # runtime-graph node.
        raw_id = detection_id(det)
        if raw_id and isinstance(upserted_id, str):
            s._raw_to_detected[raw_id] = upserted_id
        s.evidence_log.append(ev)
        step_detections.append(_detection_record(det))

    return step_detections


def _tracked_batch(
    state: Any,
    *,
    detections: list,
    projected_masks: dict[int, object],
    tracked_by_idx: dict[int, str],
    evidence_by_idx: dict[int, EvidenceItem],
    step: int,
    now: float,
    bounds_min: tuple[float, float],
    cell_size_m: float,
) -> tuple[list[dict], list[int]]:
    """The batch upsert's replace records, one per tracked detection that
    carries a projected mask, and the detection index each came from. Each
    record carries the track's voxel set accumulated over every frame it
    has been seen in."""
    batch_replaces: list[dict] = []
    batch_index_map: list[int] = []
    for i, tp in projected_masks.items():
        track_id = tracked_by_idx.get(i)
        if track_id is None:
            continue
        det = detections[i]
        base = _detection_to_mapobject(det, bounds_min, cell_size_m, now)
        voxel_set_now = (det.metadata or {}).get("voxel_set")
        voxel_z_range_now = (det.metadata or {}).get("voxel_z_range")
        voxel_set_acc, voxel_z_range_acc = _accumulate_track_voxels(
            state, track_id, voxel_set_now, voxel_z_range_now, frame_idx=step
        )
        batch_replaces.append(
            {
                "track_id": track_id,
                "base_node": base,
                "grid_mask": getattr(tp, "grid_mask", None),
                "cells": getattr(tp, "cells", None),
                "confidence": float(det.confidence),
                "now": now,
                "evidence_id": evidence_by_idx[i].id,
                "voxel_set": voxel_set_acc,
                "voxel_z_range": voxel_z_range_acc,
                "sam_label": det.label,
            }
        )
        batch_index_map.append(i)
    return batch_replaces, batch_index_map


def _detection_record(det) -> dict:
    """One detection as the per-step JSON record carries it."""
    # ``world_xy_cloud`` is a numpy array; drop it before the
    # per-step JSON sidecar, which has no use for the raw per-pixel
    # cloud.
    md_for_json = {
        k: v for k, v in (det.metadata or {}).items() if k != "world_xy_cloud"
    }
    det_record = {
        "world_xy": list(det.world_xy),
        "label": det.label,
        "confidence": float(det.confidence),
        "class_hint": det.class_hint,
        "source_tier": det.source_tier,
        "description": det.description,
        "attributes": dict(det.attributes or {}),
        "metadata": {k: _json_safe(v) for k, v in md_for_json.items()},
    }
    if det.mask is not None:
        # The BBOX CROP plus its box, not a frame-sized canvas: the
        # crop carries every set pixel and the box says where it sits,
        # so the record is the same information at the object's cost
        # rather than the sensor's.
        det_record["pixel_mask_b64"] = _encode_mask_b64(det.mask.crop)
        det_record["pixel_bbox"] = list(det.mask.bbox)
    return det_record


def _accumulate_track_voxels(
    state: Any,
    track_id: str,
    voxel_set_now: np.ndarray | None,
    voxel_z_range_now: tuple[float, float] | None,
    *,
    frame_idx: int,
) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Union the current frame's voxel set with this track's running
    accumulator. Returns ``(accumulated_voxels, accumulated_z_range)``.

    First sighting of a track installs the current frame as the
    accumulator. Subsequent frames union via ``np.unique`` so the
    voxel set monotonically grows as the drone observes the masklet
    from more angles. The matcher consumes this accumulated set, so
    asymmetric coverage against a candidate prebake improves with
    each frame.
    """
    if (
        voxel_set_now is None
        or voxel_set_now.shape[0] == 0
        or voxel_z_range_now is None
    ):
        return None, None
    prior = state._track_voxel_sets.get(track_id)
    if prior is None:
        voxels = np.asarray(voxel_set_now, dtype=np.int32).reshape(-1, 3)
        z_lo = float(voxel_z_range_now[0])
        z_hi = float(voxel_z_range_now[1])
    else:
        voxels = np.concatenate(
            [
                np.asarray(prior["voxels"], dtype=np.int32).reshape(-1, 3),
                np.asarray(voxel_set_now, dtype=np.int32).reshape(-1, 3),
            ],
            axis=0,
        )
        voxels = np.unique(voxels, axis=0)
        z_lo = min(float(prior["z_min_m"]), float(voxel_z_range_now[0]))
        z_hi = max(float(prior["z_max_m"]), float(voxel_z_range_now[1]))
    state._track_voxel_sets[track_id] = {
        "voxels": voxels,
        "z_min_m": z_lo,
        "z_max_m": z_hi,
        "last_frame": int(frame_idx),
    }
    return voxels, (z_lo, z_hi)


def _evict_stale_track_voxels(state: Any, *, current_frame: int) -> None:
    """Drop accumulator entries not refreshed in
    ``ACCUMULATOR_MAX_AGE_FRAMES`` frames. The matcher folds the
    accumulated voxel set onto the matched node's ``mask_belief``
    every frame, so eviction loses no data; only stops a stale track
    id from holding a hot voxel cloud against the next reincarnation
    of that id by SAM."""
    cutoff = current_frame - ACCUMULATOR_MAX_AGE_FRAMES
    stale = [
        tid
        for tid, entry in state._track_voxel_sets.items()
        if int(entry.get("last_frame", -10_000)) < cutoff
    ]
    for tid in stale:
        state._track_voxel_sets.pop(tid, None)


def detection_id(det) -> str:
    """Stable per-detection id.

    Precedence: the world tracker's stable id ('wt_<n>') wins when
    present; it is the canonical cross-frame identity authority for
    ``_find_track``'s exact-id match. A FRAME-LOCAL INDEX IS NEVER A
    RE-ID KEY: a ``sam3_1_<object_id>`` fallback is the per-frame
    post-NMS index, so stop N's detection 3 exact-matches stop N+1's
    unrelated detection 3 and ``_find_track`` re-homes the node 300 m
    (140#138's GT lot, four runs). With ``birth_score=0`` every SAM
    detection carries ``wt_``; a non-churning adapter track id still
    rides, and everything else keys on label@xy, a per-frame identity
    that collides only when two sightings are genuinely co-located.
    """
    meta = getattr(det, "metadata", None) or {}
    if isinstance(meta, dict):
        track = meta.get("track_id")
        if isinstance(track, str) and track.startswith("wt_"):
            return track
        if track and not str(track).startswith("sam3_1_img_"):
            return str(track)
    label = str(getattr(det, "label", "?") or "?")
    xy = getattr(det, "world_xy", None) or (0.0, 0.0)
    return f"{label}@{float(xy[0]):.0f},{float(xy[1]):.0f}"


def _detection_to_mapobject(det, bounds_min, cell_size_m, now):
    import numpy as np
    from worlds.sws.graph.model import MapObject

    meta = det.metadata or {}
    # Prefer the perception adapter's rasterised tile cells when present;
    # they are the ground truth for mask-IoU re-identification. Falls
    # back to a 1x1 cell at the projected centroid when the adapter did
    # not stamp cells (no-tile harnesses).
    raw_cells = meta.get("tile_cells")
    cells: np.ndarray | None = None
    if raw_cells is not None:
        try:
            cells_arr = np.asarray(raw_cells, dtype=np.int32).reshape(-1, 2)
            if cells_arr.size > 0:
                cells = cells_arr
        except (TypeError, ValueError):
            cells = None

    col = int((det.world_xy[0] - bounds_min[0]) / cell_size_m)
    row = int((det.world_xy[1] - bounds_min[1]) / cell_size_m)
    if cells is not None:
        centroid = (
            int(round(float(cells[:, 0].mean()))),
            int(round(float(cells[:, 1].mean()))),
        )
        bbox = (
            int(cells[:, 0].min()),
            int(cells[:, 1].min()),
            int(cells[:, 0].max()),
            int(cells[:, 1].max()),
        )
        cell_count = int(cells.shape[0])
    else:
        centroid = (row, col)
        bbox = (row, col, row, col)
        cell_count = 1
    fid_placeholder = "detected_pending"
    semantic_attributes: dict[str, dict[str, int]] = {
        key: {value: 1} for key, value in (det.attributes or {}).items()
    }
    return MapObject(
        id=fid_placeholder,
        class_name=det.class_hint,
        name=det.label,
        tags={
            "label": det.label,
            "source_tier": det.source_tier,
        }
        | ({"description": det.description} if det.description else {}),
        centroid=centroid,
        bbox=bbox,
        cell_count=cell_count,
        orientation=None,
        orientation_confidence=0.0,
        provenance="detected",
        first_seen_t=now,
        last_seen_t=now,
        observation_count=1,
        confidence=float(det.confidence),
        semantic_attributes=semantic_attributes,
        cells=cells,
    )


def _detection_to_evidence(det, now: float) -> EvidenceItem:
    return EvidenceItem(
        kind="sensor_update",
        reference_time=now,
        raw={
            "label": det.label,
            "world_xy": list(det.world_xy),
            "confidence": det.confidence,
            "description": det.description,
            "source_tier": det.source_tier,
            **(det.metadata or {}),
        },
        metadata={
            "source": det.source_tier,
            "stated_confidence": det.confidence,
            "provenance": "worlds.bench.citynav",
        },
    )


def _json_safe(v):
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    return str(v)


def _encode_mask_b64(mask) -> str:
    """PNG-encode a bool mask crop to base64."""
    import base64
    import io

    from PIL import Image

    arr = np.asarray(mask, dtype=bool)
    img = Image.fromarray((arr.astype(np.uint8) * 255), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
