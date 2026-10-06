"""The marks the Examiner's view of a candidate carries.

Algorithm 1 line 9, "Examiner grades each observed object", and §III-C,
Execution and verification: the Examiner reads a view in which the
object's map footprint and the detected masks are drawn (Set-of-Marks).
This module chooses what is drawn on the stop's frame:

* the candidate's own footprint leads its view, projected into the frame
  when it sees it: a map candidate's map footprint, or a detection's mask
  footprint from an earlier stop when this stop did not segment it again
  (:func:`footprint_mark`);
* then the masks segmented on or beside it, its own first when the
  candidate is itself a detection, nearest its centroid first
  (:func:`marks_for_target`), each captioned with its label, colour votes,
  confidence and place (:func:`mark_caption`);
* one view holding those marks, drawn on the frame of the stop being
  graded (:func:`marked_views`).

A candidate nothing marks gets no view, and the Examiner answers from text.
The drawing itself is ``worlds/perception/examiner_view.py``. Every function
here runs with the loop's lock held by the caller.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from worlds.perception.viz.color import colour_reading
from worlds.search.perception_fold import grid_boxes_meet


def marks_for_target(
    target_fid: str,
    masks: dict[str, dict[str, Any]],
    *,
    runtime_nodes: dict,
    margin_cells: int = 8,
) -> list[tuple[str, dict[str, Any]]]:
    """Current-frame masks on or beside ``target_fid``, its own first.

    A mask counts when its node's grid box, grown by ``margin_cells``,
    meets the candidate's: a lot's view carries the cars parked in it and a car's
    view carries the lot and the road beside it. Runtime masks are
    keyed by detected node id, so a candidate that is itself a
    detection leads with its own mask. Nearest to the candidate's
    centroid first, so a long feature's view keeps what sits by it.
    """
    if not target_fid:
        return []
    target = runtime_nodes.get(target_fid)
    tbox = getattr(target, "bbox", None) if target is not None else None
    tcen = getattr(target, "centroid", None) if target is not None else None
    out: list[tuple[float, int, str, dict[str, Any]]] = []
    for mask_fid, entry in masks.items():
        if mask_fid == target_fid or not isinstance(entry, dict):
            continue
        node = runtime_nodes.get(mask_fid)
        nbox = getattr(node, "bbox", None)
        if tbox is None or nbox is None or not grid_boxes_meet(nbox, tbox, margin_cells):
            continue
        region = entry.get("mask")
        area = int(region.area) if region is not None else 0
        ncen = getattr(node, "centroid", None)
        dist = (
            float(math.hypot(ncen[0] - tcen[0], ncen[1] - tcen[1]))
            if ncen is not None and tcen is not None
            else float("inf")
        )
        out.append((dist, -area, mask_fid, entry))
    out.sort(key=lambda item: (item[0], item[1], item[2]))
    marks = [(fid, entry) for _d, _a, fid, entry in out]
    direct = masks.get(target_fid)
    if direct is not None:
        marks.insert(0, (target_fid, direct))
    return marks


def footprint_mark(
    target_fid: str,
    frame: Any,
    corners: Any,
    *,
    runtime_graph: Any,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    segmented: Any = (),
) -> Any:
    """The candidate's own footprint, projected into the stop's frame, as
    the mark that leads its view: a map feature's footprint, or a
    detection's mask footprint from the graph when this stop did not
    segment it again. ``None`` for a detection this stop segmented (its
    mask in ``segmented``, this stop's masks, leads the view instead,
    :func:`marks_for_target`), when the frame carries no view corners, and
    when the footprint falls outside it."""
    from worlds.perception.examiner_view import MIN_VALID_MASK_PIXELS, Mark
    from worlds.perception.geolocate import footprint_region
    from worlds.sws.graph.mask_cache import get_mask_cache

    graph = runtime_graph
    node = (getattr(graph, "nodes", None) or {}).get(target_fid)
    if node is None or corners is None:
        return None
    is_map_feature = getattr(node, "provenance", "prebaked") == "prebaked"
    if not is_map_feature and target_fid in segmented:
        return None
    cache = get_mask_cache(graph)
    if cache is None:
        return None
    try:
        cells = cache.read_cells(target_fid)
    except KeyError:
        return None
    region = footprint_region(
        cells, tile_origin_xy, cell_size_m, corners, tuple(np.asarray(frame).shape[:2])
    )
    if region is None or region.area < MIN_VALID_MASK_PIXELS:
        return None
    if is_map_feature:
        label = str(getattr(node, "name", None) or getattr(node, "class_name", "?"))
        caption = f"the candidate's own map footprint ({label})"
    else:
        tags = getattr(node, "tags", None) or {}
        label = str(getattr(node, "name", None) or tags.get("label") or getattr(node, "class_name", "?"))
        caption = f"the candidate's mask footprint from an earlier stop ({label})"
    return Mark(fid=target_fid, region=region, caption=caption)


def mark_caption(
    fid: str,
    *,
    runtime_nodes: dict,
    world_xy: Callable[[str], tuple[float, float] | None],
) -> str:
    """What the legend says beside a mark: label, colour votes, its ground."""
    node = runtime_nodes.get(fid)
    if node is None:
        return "(no node)"
    tags = getattr(node, "tags", None) or {}
    label = str(getattr(node, "name", None) or tags.get("label") or getattr(node, "class_name", "?"))
    parts = [label]
    colour = colour_reading((getattr(node, "semantic_attributes", None) or {}).get("color"))
    if colour:
        parts.append("colour " + colour)
    conf = getattr(node, "confidence", None)
    if conf is not None:
        parts.append(f"conf {float(conf):.2f}")
    xy = world_xy(fid)
    if xy is not None:
        parts.append(f"world_xy=({xy[0]:.1f}, {xy[1]:.1f})")
    return "; ".join(parts)


def marked_views(
    record: Any,
    *,
    target_fid: str,
    runtime_graph: Any,
    tile_origin_xy: tuple[float, float],
    cell_size_m: float,
    world_xy: Callable[[str], tuple[float, float] | None],
) -> list[tuple[str, bytes]]:
    """Return the marked view backing the observation as a one-item list,
    or ``[]``.

    The view is drawn on the frame of the stop's perception ``record`` (a
    :class:`StopPerception` that carries a frame) and labelled with its
    legend: a map candidate's own footprint first, then the masks on or
    beside it. When nothing marks the candidate there is no view, and the
    examiner falls back to the text path inside ``score_one_candidate_vlm``.
    """
    from worlds.perception.examiner_view import MAX_MARKS, Mark, render_marked_view

    runtime_nodes = getattr(runtime_graph, "nodes", None) or {}
    own = footprint_mark(
        target_fid,
        record.frame,
        record.corners,
        runtime_graph=runtime_graph,
        tile_origin_xy=tile_origin_xy,
        cell_size_m=cell_size_m,
        segmented=record.masks,
    )
    marks: list[Mark] = [own] if own is not None else []
    for fid, entry in marks_for_target(
        target_fid,
        record.masks,
        runtime_nodes=runtime_nodes,
    ):
        region = entry.get("mask")
        if region is None:
            continue
        marks.append(
            Mark(fid=fid, region=region, caption=mark_caption(fid, runtime_nodes=runtime_nodes, world_xy=world_xy))
        )
    if not marks:
        return []
    rendered = render_marked_view(record.frame, marks[:MAX_MARKS])
    if rendered is None:
        return []
    jpeg, legend = rendered
    label = (
        f"marked view of candidate {target_fid}; each numbered badge "
        "sits beside an outlined mask, legend:\n      " + "\n      ".join(legend)
    )
    return [(label, jpeg)]
