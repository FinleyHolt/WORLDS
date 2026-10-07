"""Runtime updates to the Structured World State: what perception writes into G.

Paper §III-B, "Updates from perception": detections, projected into the
prior's map frame, are matched by class and position; a re-observation
refines its runtime node, an unmatched detection becomes a new node, and no
detection merges into a prior feature. Every upsert below runs these steps:

  match            which runtime node, if any, a detection re-observes
                   (:mod:`worlds.sws.graph.runtime_match`); prior nodes are
                   never candidates.
  merge            a re-observation refines its node: footprint, running
                   confidence, observation count, attribute votes (its
                   colour among them) (:func:`_merge_observation`,
                   :func:`_next_view`).
  insert           an unmatched detection becomes a new ``detected_<N>``
                   node (:func:`_insert`).
  relation update  the node's footprint relations against its grid
                   neighbourhood, by the bake's rule table
                   (:mod:`worlds.sws.graph.runtime_edges`).

A runtime node carries ``provenance="detected"``. The one write perception
makes to a prior node is its percept (:func:`upsert_prior_percept`): a colour
read, never its geometry. Footprints live in the graph's mask cache, whose
touched rows alone are rescored per upsert.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from worlds.sws.graph.mask_cache import MaskCache, cells_from_source, get_mask_cache
from worlds.sws.graph.model import MapObject, ObjectGraph
from worlds.sws.graph.runtime_edges import emit_edges_for_rows, purge_edges
from worlds.sws.graph.runtime_match import find_existing_track, match_detection


# ---------------------------------------------------------------------------
# A prior node's percept
# ---------------------------------------------------------------------------


# The colour keys one colour read (``viz/color.py``) produces; they move together.
_BEST_VIEW_COLOR_KEYS = ("color", "color_conf")


def apply_best_view_color(node: MapObject, color_attrs: dict, px: int) -> None:
    """Replace the node's colour buckets with ``color_attrs`` iff this frame's
    in-view mask pixel count ``px`` exceeds the stored ``best_view_px``, so
    the colour comes from the view where the object subtended the most pixels.
    """
    if px <= node.best_view_px:
        return
    node.best_view_px = px
    for key in _BEST_VIEW_COLOR_KEYS:
        node.semantic_attributes[key] = {str(color_attrs[key]).strip(): 1}


def upsert_prior_percept(graph: ObjectGraph, fid: str, color_attrs: dict, *, px: int) -> None:
    """Fold a colour read over a prior node's projected footprint onto it
    (best-view rule) and bump ``observation_count``, so it reads as
    ``prior_confirmed``. The geometry is never touched.
    """
    node = graph.nodes[fid]
    apply_best_view_color(node, color_attrs, px)
    node.observation_count += 1


# ---------------------------------------------------------------------------
# Shared by every upsert
# ---------------------------------------------------------------------------


def _mask_cache(graph: ObjectGraph) -> MaskCache:
    """The graph's mask cache, which episode setup attaches to every block
    (``attach_mask_cache``, or the bake's sidecar)."""
    cache = get_mask_cache(graph)
    if cache is None:
        raise RuntimeError("the graph has no mask cache attached (attach_mask_cache)")
    return cache


def _next_detected_id(graph: ObjectGraph) -> str:
    """The next ``detected_<idx>`` id, from a counter cached on the graph."""
    counter = graph.__dict__.get("_next_detected_idx")
    if counter is None:
        counter = 1 + max(
            (int(nid[len("detected_") :]) for nid in graph.nodes if nid.startswith("detected_")),
            default=-1,
        )
    graph.__dict__["_next_detected_idx"] = counter + 1
    return f"detected_{counter}"


def _insert(graph: ObjectGraph, cache: MaskCache, node: MapObject, cells: np.ndarray) -> str:
    """Insert: ``node`` enters G as a new ``detected_<N>`` node, its
    footprint ``cells`` join the mask cache and its relations are built
    against the rest of the graph. Returns the new id."""
    fid = _next_detected_id(graph)
    node.id = fid
    graph.nodes[fid] = node
    cache.add(
        fid,
        cells,
        centroid=(float(node.centroid[0]), float(node.centroid[1])),
        cell_count=int(node.cell_count),
    )
    emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[fid]]))
    graph.edges.setdefault(fid, [])
    return fid


# ---------------------------------------------------------------------------
# Untracked detections: geolocated, on none of the tile's cells
# ---------------------------------------------------------------------------


def upsert_detected(graph: ObjectGraph, node: MapObject, frame_nodes: set[str]) -> str:
    """Upsert one detection whose mask covers none of the tile's cells (a
    live frame past the tile's edge), at the cell its world position names.

    Merges into a :func:`~worlds.sws.graph.runtime_match.match_detection`
    match or inserts a new node with its bbox footprint. Returns the id and
    adds it to ``frame_nodes``; a match already there is not merged again,
    so one frame is one view of a node.
    """
    graph.invalidate_proximity_index()
    cache = _mask_cache(graph)
    matched = match_detection(graph, node)
    if matched is not None:
        if matched not in frame_nodes:
            _merge_observation(graph.nodes[matched], node)
            frame_nodes.add(matched)
        return matched
    fid = _insert(graph, cache, node, cells_from_source(None, node.bbox, cache.grid_shape))
    frame_nodes.add(fid)
    return fid


def _merge_observation(existing: MapObject, new: MapObject) -> None:
    """Merge: fold a repeat observation into its node (count, running-mean
    confidence, attribute votes)."""
    existing.observation_count += 1
    existing.confidence = _running_mean(existing.confidence, existing.observation_count, new.confidence)
    _add_attribute_votes(existing, new)


def _running_mean(mean: float, n: int, value: float) -> float:
    """The mean of ``n`` observations: ``mean`` over the first ``n - 1``,
    then ``value``."""
    return (mean * (n - 1) + float(value)) / n


def _add_attribute_votes(existing: MapObject, new: MapObject) -> None:
    """Add the new view's attribute reads to the node's ``{value: count}`` votes."""
    for key, observed in new.semantic_attributes.items():
        bucket = existing.semantic_attributes.setdefault(key, {})
        for value, count in observed.items():
            bucket[value] = bucket.get(value, 0) + int(count)


# ---------------------------------------------------------------------------
# Tracked detections: a full ground mask per track, re-identified across frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Footprint:
    """One frame's 2 m footprint of a detection: its flat cell ids (in the
    cache's row-major order), cell count, centroid cell and bbox."""

    cells: np.ndarray
    cell_count: int
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]


def _footprint(cells: np.ndarray, cache: MaskCache) -> _Footprint:
    """The footprint of unique ``(row, col)`` tile ``cells`` in row-major order."""
    hm_rows, hm_cols = cells[:, 0], cells[:, 1]
    return _Footprint(
        cells=(hm_rows * cache.W + hm_cols).astype(np.int32),
        cell_count=int(hm_rows.size),
        centroid=(int(round(float(hm_rows.mean()))), int(round(float(hm_cols.mean())))),
        bbox=(
            int(hm_rows.min()),
            int(hm_cols.min()),
            int(hm_rows.max()),
            int(hm_cols.max()),
        ),
    )


def _voxel_union(prior: np.ndarray | None, voxel_sets: list[np.ndarray]) -> np.ndarray:
    """Unique ``(z, row, col)`` union of ``prior`` and ``voxel_sets``."""
    parts = [np.asarray(v, dtype=np.int32).reshape(-1, 3) for v in voxel_sets]
    if prior is not None:
        parts.insert(0, prior)
    return np.unique(np.concatenate(parts, axis=0), axis=0)


@dataclass(frozen=True)
class _View:
    """One frame's sightings of one node as one view: the union of their cells
    and voxels, their highest confidence, and the sighting with the most
    cells (``lead``), whose track id, name, tags and attribute reads the node
    takes."""

    lead: dict
    footprint: _Footprint
    voxel_sets: list[np.ndarray]
    confidence: float


def _view(sightings: list[dict], cache: MaskCache) -> _View:
    """The one view ``sightings`` (one frame's, of one node) make."""
    return _View(
        lead=max(sightings, key=lambda r: len(r["cells"])),
        footprint=_footprint(np.unique(np.concatenate([r["cells"] for r in sightings]), axis=0), cache),
        voxel_sets=[r["voxel_set"] for r in sightings],
        confidence=max(float(r["confidence"]) for r in sightings),
    )


def _set_geometry(node: MapObject, view: _View, voxels: np.ndarray) -> None:
    """The node takes the view's footprint, ``voxels`` and its lead's track id
    (so the next frame's exact-id match lands on it)."""
    footprint = view.footprint
    node.track_id = view.lead["track_id"]
    node.centroid = footprint.centroid
    node.bbox = footprint.bbox
    node.cell_count = footprint.cell_count
    node.voxels = voxels


def _first_view(node: MapObject, view: _View) -> None:
    """A node's first view sets it: geometry, confidence, one observation
    and the lead's name, tags and attribute reads."""
    lead = view.lead["base_node"]
    _set_geometry(node, view, _voxel_union(None, view.voxel_sets))
    node.confidence = view.confidence
    node.observation_count = 1
    node.name = lead.name
    node.tags = dict(lead.tags)
    node.semantic_attributes = {key: dict(votes) for key, votes in lead.semantic_attributes.items()}


def _next_view(node: MapObject, view: _View) -> None:
    """Merge: the latest view's footprint, a running-mean confidence, and the
    lead's attribute votes and voxels added to the node's."""
    _set_geometry(node, view, _voxel_union(node.voxels, view.voxel_sets))
    node.observation_count += 1
    node.confidence = _running_mean(node.confidence, node.observation_count, view.confidence)
    _add_attribute_votes(node, view.lead["base_node"])


def _replace_cache_row(cache: MaskCache, fid: str, footprint: _Footprint) -> None:
    """The node's mask-cache row takes the latest footprint, in place."""
    cache.replace(
        fid,
        footprint.cells,
        centroid=(float(footprint.centroid[0]), float(footprint.centroid[1])),
        cell_count=footprint.cell_count,
    )


def _check_replace(r: dict, cache: MaskCache) -> None:
    """Refuse a replace record whose cells are not on the cache's grid."""
    cells = r["cells"]
    if cells.min() < 0 or cells[:, 0].max() >= cache.H or cells[:, 1].max() >= cache.W:
        raise ValueError(f"cells off the cache grid {cache.grid_shape}")


def upsert_tracked_detected_batch(graph: ObjectGraph, replaces: list[dict]) -> list[str]:
    """Upsert one frame's tracked detections, each with its ground cells on
    the tile grid and its voxels.

    ``replaces`` holds one record per detection: ``track_id``, ``base_node``
    (class, tags, label and attribute reads), ``cells`` (its unique tile
    ``(row, col)`` rows in row-major order), ``confidence``,
    ``voxel_set`` and ``voxel_z_range``. The steps:

    1. match every record against the graph as it stood
       (:func:`~worlds.sws.graph.runtime_match.find_existing_track`: the
       track id, then 3D voxel coverage within the class);
    2. insert the first sightings in order. A first sighting that matches
       a node an earlier one of this frame started is a fragment of it,
       and that node is set again from all its fragments;
    3. merge each re-observed node once, from all the frame's records that
       matched it, and replace its mask-cache row in place;
    4. one relation update over the re-observed rows: one purge, one
       ``sparse_edges_for_rows`` call, which emits each pair once.

    All records landing on one node make one :class:`_View` (one
    observation), and relations end computed from the frame's final footprints.

    Returns, in input order, the node each record landed on.
    """
    cache = _mask_cache(graph)
    for r in replaces:
        _check_replace(r, cache)
    graph.invalidate_proximity_index()

    # Matched before anything of this frame lands, since the inserts change the graph.
    landed: list[str | None] = [find_existing_track(graph, r) for r in replaces]
    seen: dict[str, list[dict]] = {}
    for r, fid in zip(replaces, landed):
        if fid is not None:
            seen.setdefault(fid, []).append(r)
    re_observed = list(seen)

    # A first sighting can only match a node an earlier one of this frame started.
    for i, r in enumerate(replaces):
        if landed[i] is not None:
            continue
        fid = find_existing_track(graph, r)
        if fid is None:
            view = _view([r], cache)
            _first_view(view.lead["base_node"], view)
            fid = _insert(graph, cache, view.lead["base_node"], view.footprint.cells)
            seen[fid] = [r]
        else:
            seen[fid].append(r)
            view = _view(seen[fid], cache)
            _first_view(graph.nodes[fid], view)
            _replace_cache_row(cache, fid, view.footprint)
            purge_edges(graph, [fid])
            emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[fid]]))
        landed[i] = fid

    for fid in re_observed:
        view = _view(seen[fid], cache)
        _next_view(graph.nodes[fid], view)
        _replace_cache_row(cache, fid, view.footprint)
    purge_edges(graph, re_observed)
    if re_observed:
        emit_edges_for_rows(graph, cache, np.array([cache._fid_to_idx[f] for f in re_observed], dtype=np.int32))
    return landed
