"""Feature graph data structures for spatial relationship modelling.

Core types:
  MapObject   : a spatial feature: geometry, OSM tags, and for a runtime
                node its observation counters and attribute votes
  SpatialEdge : a directed spatial relationship (contains, overlaps, adjacent)
  ObjectGraph : dict-backed spatial graph, nodes keyed by id
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from worlds.sws.spatial import compass_bearing_deg, compass_direction


@dataclass
class MapObject:
    """A feature in the spatial graph: the paper's object tuple o = (M_o, μ_o),
    with μ_o the ``centroid`` (row, col) and M_o the footprint cells.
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
    provenance: str = "prebaked"  # "prebaked" (OSM) | "detected"
    # In-view mask pixels behind the colour read stored on the node; a read
    # from a frame where the object subtended more pixels replaces it.
    best_view_px: int = 0
    observation_count: int = 0
    confidence: float = 1.0  # aggregated detection confidence [0,1]
    # {attribute_key: {value: count}}: the colour read (``color``,
    # ``color_conf``) from the best view; a prior node gets one once a percept lands.
    semantic_attributes: dict[str, dict[str, int]] = field(default_factory=dict)
    # The world tracker's ``wt_<n>`` id; None for prior nodes and for
    # detections on none of the tile's cells (``runtime.upsert_detected``).
    track_id: str | None = None
    # ``(N, 3) int32`` unique ``(z, row, col)`` voxels on the 0.5 m lattice,
    # the union over every frame that observed it (runtime nodes only). An
    # update replaces the array, never mutates it.
    voxels: np.ndarray | None = None
    # ``(N, 2) int32`` (row, col) grid cells as the builder made them; None
    # when loaded from a bake (cells then come from ``features.json``) and on
    # runtime nodes, whose footprint lives in the mask cache.
    cells: np.ndarray | None = None


@dataclass(slots=True)
class SpatialEdge:
    """A directed footprint relation between two MapObjects.

    ``contains`` (A's footprint holds all of B's), ``overlaps`` (shared cells,
    ``overlap_fraction`` of the smaller), or ``adjacent`` (touching within one
    cell). Pairs that do not touch have no edge; ``ObjectGraph.proximity``
    answers distance queries.
    """

    target_id: str  # The neighbor feature ID
    relation: str | None  # "contains" | "overlaps" | "adjacent"
    centroid_direction: str | None = None  # centroid-to-centroid; unset for "contains"
    centroid_distance_m: float | None = None  # Populated on every edge
    overlap_fraction: float | None = None  # Populated only when relation == "overlaps"


@dataclass
class ObjectGraph:
    """Pre-computed spatial relationship graph over tile features."""

    nodes: dict[str, MapObject]  # id -> node
    edges: dict[str, list[SpatialEdge]]  # id -> [edges]
    cell_size_m: float  # metres per grid cell; sourced from the tile's _meta.json
    # ``(fids, cKDTree)`` over node centroids in grid cells, built on the first
    # ``proximity()`` call and reset by the upserts; never serialised.
    _proximity_index: object | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def invalidate_proximity_index(self) -> None:
        """Drop the cached centroid kd-tree; call after adding, removing or
        moving nodes."""
        self._proximity_index = None

    def proximity(
        self,
        fid: str,
        max_m: float,
        *,
        top_k: int | None = None,
        categories: list[str] | None = None,
    ) -> list[dict]:
        """Nodes (not ``fid`` itself) whose centroid is within ``max_m``
        metres of ``fid``'s, each as::

            {
                "neighbor_id": <fid>,
                "distance_m": <float, rounded to 1 decimal>,
                "direction": <8-cardinal name>,
                "name": <neighbour.name if set>,
                "category": <neighbour.class_name>,
            }

        sorted by ``distance_m``. ``top_k`` truncates; ``categories`` is a
        case-insensitive class_name filter.
        """
        if fid not in self.nodes:
            return []
        me = self.nodes[fid]
        my_r, my_c = float(me.centroid[0]), float(me.centroid[1])

        cat_filter: set[str] | None = None
        if categories:
            cat_filter = {
                str(c).strip().lower() for c in categories if str(c).strip()
            } or None

        cell = float(self.cell_size_m)
        radius_cells = max_m / cell

        idx = self._proximity_index
        if idx is None:
            from scipy.spatial import cKDTree  # type: ignore[attr-defined]

            fids: list[str] = []
            coords: list[tuple[float, float]] = []
            for f, n in self.nodes.items():
                coords.append((float(n.centroid[0]), float(n.centroid[1])))
                fids.append(f)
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
            n = self.nodes[nfid]
            if cat_filter is not None:
                cls = n.class_name.strip().lower()
                if cls not in cat_filter:
                    continue
            cr, cc = float(n.centroid[0]), float(n.centroid[1])
            dr = cr - my_r
            dc = cc - my_c
            d_m = ((dr * dr + dc * dc) ** 0.5) * cell
            if d_m > max_m:
                continue
            entry: dict = {
                "neighbor_id": nfid,
                "distance_m": round(d_m, 1),
                "direction": compass_direction(compass_bearing_deg(dr, dc)),
            }
            if n.name:
                entry["name"] = n.name
            entry["category"] = n.class_name
            out.append(entry)

        out.sort(key=lambda e: e["distance_m"])
        if top_k is not None and top_k > 0:
            out = out[:top_k]
        return out
