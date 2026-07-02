"""Feature graph data structures for spatial relationship modelling.

Core types:
  MapObject  — a spatial feature with geometry, metadata, and descriptors
  SpatialEdge  — a directed spatial relationship (contains, overlaps, adjacent)
  ObjectGraph — dict-backed spatial graph with per-class object sets O_n^{(c)}
  GridDomain   — raster grid X = {1..H} × {1..W} per heater_notes.tex
  GeoreferencingTransform — the function g : X → R² (pixel → world)
  WorldState   — W_n snapshot carrying (I, g, V_n, {M_n^c, O_n^c}_c) pieces
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from worlds.sws.scene import LabelMask
    from worlds.sws.store import FeatureStore

# 8-cardinal compass wedges used by ObjectGraph.proximity. Mirrors the table
# the bake uses (builder/edge_ops emit edge directions through atan2(-dr, dc)
# bucketing) so on-the-fly proximity directions agree with stored edge
# directions. (lo_deg_inclusive, hi_deg_exclusive, name).
_DIRECTION_WEDGES_8: tuple[tuple[float, float, str], ...] = (
    (337.5, 360.0, "north"),
    (0.0, 22.5, "north"),
    (22.5, 67.5, "northeast"),
    (67.5, 112.5, "east"),
    (112.5, 157.5, "southeast"),
    (157.5, 202.5, "south"),
    (202.5, 247.5, "southwest"),
    (247.5, 292.5, "west"),
    (292.5, 337.5, "northwest"),
)


def _bearing_to_8cardinal(bearing_deg: float) -> str:
    b = float(bearing_deg) % 360.0
    for lo, hi, name in _DIRECTION_WEDGES_8:
        if lo <= b < hi:
            return name
    return "north"


@dataclass
class GridDomain:
    """Raster grid X = {1..H} × {1..W} with cell resolution.

    Always 0-indexed in numpy arrays. H = row count (north→south),
    W = column count (west→east). cell_size_m is metric resolution.
    """

    height: int
    width: int
    cell_size_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


@dataclass
class GeoreferencingTransform:
    """The function g : X → R² that maps pixel (row, col) to world coords.

    ``bbox_utm`` is (west, south, east, north) in the tile's UTM frame;
    ``crs_utm`` is a pyproj CRS string (e.g. "EPSG:32614"). Pixel center
    corresponds to (row+0.5, col+0.5).
    """

    bbox_utm: tuple[float, float, float, float]
    crs_utm: str
    grid_dim: int

    def pixel_to_utm(self, row: float, col: float) -> tuple[float, float]:
        west, south, east, north = self.bbox_utm
        utm_x = west + (col + 0.5) / self.grid_dim * (east - west)
        utm_y = north - (row + 0.5) / self.grid_dim * (north - south)
        return utm_x, utm_y


@dataclass
class MapObject:
    """A feature in the spatial graph.

    Formal object tuple o = (M_o, μ_o, A_o, c_o) per heater_notes.tex:
      μ_o   — ``centroid`` (row, col)
      A_o   — ``area_m2`` (derived from cell_count × cell_size_m²)
      M_o   — materialized on demand from ``cells``/``boundary``
      c_o   — ``descriptors`` (eastmost, nearest road, riverside, …)

    Runtime fields (``provenance="detected"``) carry per-observation metadata
    so the orchestrator can trust-weight and age detected nodes independently
    of prebaked OSM / CityRefer nodes.
    """

    id: str  # "roads_5", "water_0", "pois_12", "detected_0"
    class_name: str  # class c ∈ V_n: "roads", "water", "buildings", "pois", "landuse"
    name: str | None
    tags: dict[str, str]
    centroid: tuple[int, int]  # μ_o, (row, col)
    bbox: tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col)
    cell_count: int
    orientation: float | None  # Degrees [0, 180), 0=N-S, 90=E-W
    orientation_confidence: float = 0.0  # 0=round/ambiguous, 1=clearly linear
    geo: tuple[float, float] | None = None  # (lat, lon) WGS84 centroid
    boundary: list[list[float]] | None = None  # [[row, col, nr, nc], ...]
    area_m2: float = 0.0  # A_o; bake stamps cell_count × graph.cell_size_m²
    descriptors: list[str] = field(default_factory=list)  # c_o
    # Natural-language descriptions of this object (CityRefer ships ~4-6 per
    # object, e.g. "this is a building with a gray roof and red walls...").
    # Prebaked datasets without per-object NL leave this empty.
    #
    # GROUND-TRUTH LABEL LEAK: do NOT surface this field to any runtime LLM
    # agent (Stage 1 reasoner, Stage 2 tools reasoner, examiner, judge, or
    # MLLM subagent). The per-object descriptions are the
    # superset CityRefer drew the operator instruction from; the per-episode
    # instruction is one item of this list. An agent that can read both can
    # string-match its instruction back to the matching catalogue entry and
    # recover ground-truth target id without ever looking at the world. The
    # CityNav benchmark protocol provides only the single per-episode
    # instruction (see worlds/bench/bake_citynav_features.py:145 for
    # the bake-side rule and worlds/search/llm/tools.py
    # for the tool-surface wall in search_features and get_feature_context).
    # New tools, new dashboards, and new evaluators all inherit this
    # constraint — if a feature dict is going to an LLM, descriptions stays
    # behind. The field stays on MapObject so non-LLM consumers (audit,
    # ground-truth scoring, dataset analysis) can still read it.
    descriptions: list[str] = field(default_factory=list)
    provenance: str = "prebaked"  # "prebaked" (OSM / CityRefer) | "detected"
    # Prebake feature id this detection corresponds to (class-compatible
    # prebake whose footprint overlaps the detection mask above threshold
    # at first insertion). Informational only: the prebake node is never
    # mutated, so this link is what downstream audit tools use to tell
    # "new detection" from "detection that confirms the map".
    matched_prebake_id: str | None = None
    first_seen_t: float | None = None  # wall-clock of first observation
    last_seen_t: float | None = None
    observation_count: int = 0
    confidence: float = 1.0  # aggregated detection confidence [0,1]
    # P(this node is the instruction's referent | observations). Default 0.0
    # so unscored nodes bias the planner zero (the visibility multiplier is
    # 1 + lambda * field). Populated at runtime by the node-betting subagent.
    is_target_confidence: float = 0.0
    embedding: list[float] | None = None  # optional vector for dedup / re-id
    evidence_refs: list[str] = field(
        default_factory=list
    )  # stable EvidenceItem.id back-links
    semantic_attributes: dict[str, dict[str, int]] = field(default_factory=dict)
    # Tracker-assigned stable identity across frames. None for prebake nodes
    # and for untracked point detections; set by SAM 3.1 Video (or any
    # tracking adapter that writes ``DetectedObject.metadata["track_id"]``)
    # when a detection is associated with a persistent masklet.
    track_id: str | None = None
    # Sparse 3D mask belief: (list of (z, row, col), list of float in [0, 1])
    # representing the posterior P(voxel ∈ object) on the 0.5 m fine grid,
    # accumulated across the frames that have observed this track. Only
    # populated for provenance="detected" nodes with a real segmentation
    # mask. Sparse form so sidecars stay compact; dense (D, H, W) or 2D
    # max-projection reconstruction happens at the rendering boundary.
    mask_belief: tuple[list[list[int]], list[float]] | None = None
    # World z range (z_min_m, z_max_m) of the accumulated 3D belief.
    # Cached alongside mask_belief so the matcher can apply the z gap
    # sanity gate without re-deriving from voxel indices on every match.
    # None until the first 3D observation lands.
    voxel_z_range: tuple[float, float] | None = None
    # Open-vocab attributes observed on detected nodes: {attribute_key: {value: count}}.
    # Keys are not whitelisted (color, material, text_span, vlm_descriptor, …);
    # counts accumulate across upserts so repeated colour readings reinforce each other.
    # Prebaked nodes leave this empty.
    # Optional rasterised tile-grid cells, shape ``(N, 2) int32`` (row, col).
    # Detected nodes carry the projected mask cells the perception adapter
    # stamped on ``DetectedObject.metadata["tile_cells"]``; the runtime
    # upsert feeds them to MaskCache so mask-IoU re-identification works on
    # real mask geometry. Prebake nodes leave this ``None`` (cells come
    # from ``features.json`` via ``cells_hint`` during cache load).
    cells: np.ndarray | None = None


@dataclass(slots=True)
class SpatialEdge:
    """A directed spatial edge between two MapObjects.

    Every edge carries ``centroid_distance_m``. Directions come in two flavors
    because they convey different things:

    * ``centroid_direction`` — cardinal from source centroid to target centroid.
      "Which side is the other object's bulk on?" Populated on every edge
      except ``contains`` (containment has no side — B sits inside A).
    * ``avs_direction`` + ``avs_confidence`` — shape-aware direction via
      Attention Vector Sum over the source's cells weighted by proximity to
      the nearest cell of the target. "Which side is the other object's
      closest point on, adjusted for my shape?" Populated only on ``adjacent``
      and ``None`` (relation) edges; for ``overlaps`` the proximal cell sits
      inside the source mask and AVS degenerates, and ``contains`` has no
      direction at all.

    Other fields per relation:

    * ``contains``  — A fully contains B (overlap == B.cell_count).
                      No directions. Only ``centroid_distance_m``.
    * ``overlaps``  — Partial overlap. ``overlap_fraction`` +
                      ``centroid_direction``. No AVS.
    * ``adjacent``  — Touching within one cell. Both direction flavors.
    * ``None``      — No topological relation. Both directions plus
                      ``avs_distance_m`` (nearest-cell distance at which AVS
                      was measured). Centroid distance and AVS distance
                      differ for elongated objects: a building 50 m from a
                      river bend has avs≈50m but centroid distance can be
                      200m to the river's mass center.

    Pairs too far apart to be interesting (configurable cutoff in the builder)
    emit no edge at all.
    """

    target_id: str  # The neighbor feature ID
    relation: str | None  # "contains" | "overlaps" | "adjacent" | None
    centroid_direction: str | None = None  # centroid-to-centroid; unset for "contains"
    avs_direction: str | None = None  # AVS at proximal cell; adjacent + None only
    avs_confidence: float | None = (
        None  # AVS directional confidence; pairs with avs_direction
    )
    centroid_distance_m: float | None = None  # Populated on every edge
    overlap_fraction: float | None = None  # Populated only when relation == "overlaps"
    avs_distance_m: float | None = None  # Populated only when relation is None


@dataclass
class ObjectGraph:
    """Pre-computed spatial relationship graph over tile features.

    ``objects_by_class`` materializes the per-class object sets
    O_n^{(c)} from the spec: keys are category strings, values are dicts
    from feature id to MapObject restricted to that category.
    """

    nodes: dict[str, MapObject]  # id -> node
    edges: dict[str, list[SpatialEdge]]  # id -> [edges]
    cell_size_m: float  # metres per grid cell; sourced from the tile's _meta.json
    objects_by_class: dict[str, dict[str, MapObject]] = field(default_factory=dict)
    step_index: int = 0  # n in W_n, bumped by upsert_detected when threaded
    tau: float | None = None  # τ_n, wall-clock seconds of the latest update
    # Lazy proximity index: ``(fids, cKDTree)`` over node centroids in grid
    # cells, or ``None`` until the first ``proximity()`` call. Mutators
    # (upsert_*) reset this to None to force a rebuild on next query. Not
    # serialised: ``init=False`` keeps it out of __init__ signatures, and
    # graph IO only reads ``nodes`` / ``edges`` so the cache is dropped on
    # save/load.
    _proximity_index: object | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def objects(self, category: str) -> dict[str, MapObject]:
        """Return O_n^{(c)} for a single class. Empty dict if absent."""
        return self.objects_by_class.get(category, {})

    @property
    def classes(self) -> frozenset[str]:
        """V_n: live set of classes currently present in the graph."""
        return frozenset(self.objects_by_class.keys())

    def invalidate_proximity_index(self) -> None:
        """Drop the cached centroid kd-tree. Mutators must call this after
        adding, removing, or moving nodes so the next ``proximity()`` query
        rebuilds against current state."""
        self._proximity_index = None

    def proximity(
        self,
        fid: str,
        max_m: float,
        *,
        top_k: int | None = None,
        categories: list[str] | None = None,
    ) -> list[dict]:
        """Return nodes whose centroid is within ``max_m`` metres of ``fid``.

        Replaces the prior pattern of iterating ``relation=null`` proximity
        edges in ``self.edges[fid]``. The bake no longer stores those edges
        once Phase 2 lands; this method is the single supported way to ask
        "what is near this feature?". Self is excluded from the result.

        Builds a centroid kd-tree on first call and caches it on the graph.
        Subsequent calls reuse it until a mutation invalidates the cache.

        Each result entry is::

            {
                "neighbor_id": <fid>,
                "distance_m": <float, rounded to 1 decimal>,
                "direction": <8-cardinal name>,
                "name": <neighbour.name if set>,
                "category": <neighbour.class_name if set>,
            }

        sorted by ``distance_m`` ascending. ``top_k`` truncates the result.
        ``categories`` is a case-insensitive class_name filter.
        """
        if fid not in self.nodes:
            return []
        me = self.nodes[fid]
        try:
            my_r = float(me.centroid[0])
            my_c = float(me.centroid[1])
        except (TypeError, ValueError, IndexError, AttributeError):
            return []

        cat_filter: set[str] | None = None
        if categories:
            cat_filter = {
                str(c).strip().lower() for c in categories if str(c).strip()
            } or None

        cell = float(self.cell_size_m)
        radius_cells = (max_m / cell) if cell > 0 else max_m

        idx = self._proximity_index
        if idx is None:
            from scipy.spatial import cKDTree  # type: ignore[attr-defined]

            fids: list[str] = []
            coords: list[tuple[float, float]] = []
            for f, n in self.nodes.items():
                try:
                    coords.append((float(n.centroid[0]), float(n.centroid[1])))
                    fids.append(f)
                except (TypeError, ValueError, IndexError, AttributeError):
                    continue
            if not fids:
                self._proximity_index = (fids, None)
            else:
                arr = np.asarray(coords, dtype=np.float64)
                self._proximity_index = (fids, cKDTree(arr))
            idx = self._proximity_index

        fids, tree = idx  # type: ignore[misc]
        if not fids or tree is None:
            return []

        near_idxs = tree.query_ball_point((my_r, my_c), r=radius_cells)
        out: list[dict] = []
        for i in near_idxs:
            nfid = fids[i]
            if nfid == fid:
                continue
            n = self.nodes.get(nfid)
            if n is None:
                continue
            if cat_filter is not None:
                cls = (n.class_name or "").strip().lower()
                if cls not in cat_filter:
                    continue
            try:
                cr = float(n.centroid[0])
                cc = float(n.centroid[1])
            except (TypeError, ValueError, IndexError, AttributeError):
                continue
            dr = cr - my_r
            dc = cc - my_c
            d_m = ((dr * dr + dc * dc) ** 0.5) * cell
            if d_m > max_m:
                continue
            angle_rad = math.atan2(-dr, dc)
            bearing = (90.0 - math.degrees(angle_rad)) % 360.0
            entry: dict = {
                "neighbor_id": nfid,
                "distance_m": round(d_m, 1),
                "direction": _bearing_to_8cardinal(bearing),
            }
            if n.name:
                entry["name"] = n.name
            if n.class_name:
                entry["category"] = n.class_name
            out.append(entry)

        out.sort(key=lambda e: e["distance_m"])
        if top_k is not None and top_k > 0:
            out = out[:top_k]
        return out


@dataclass
class WorldState:
    """W_n snapshot assembling the formal pieces in a single object.

    ``scene`` is the tile's semantic raster layer: an unordered list of
    ``LabelMask`` records (one mask per label). Consumers that still
    need the legacy int-grid contract call
    ``world_state.scene.scene_to_label_code_grid`` at the boundary.
    """

    grid_domain: GridDomain
    scene: list["LabelMask"] = field(default_factory=list)
    height_map: np.ndarray | None = None
    georef: GeoreferencingTransform | None = None  # g
    object_graph: ObjectGraph | None = None
    feature_store: Optional["FeatureStore"] = None
    utility_prompt: str | None = None  # U_n
    step_index: int = 0  # n
    tau: float | None = None  # τ_n

    @property
    def classes(self) -> frozenset[str]:
        """V_n: live class set, sourced from the feature graph."""
        if self.object_graph is None:
            return frozenset()
        return self.object_graph.classes

    def as_world_dict(self) -> dict:
        """Flatten to a dict for callers that want keyword-style access."""
        return {
            "scene": self.scene,
            "height_map": self.height_map,
            "georef": self.georef,
            "object_graph": self.object_graph,
            "feature_store": self.feature_store,
            "utility_prompt": self.utility_prompt,
            "step_index": self.step_index,
            "tau": self.tau,
        }
