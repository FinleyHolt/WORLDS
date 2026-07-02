"""Feature graph construction from tile features.

Computes three topological primitives between features — contains,
overlaps, and adjacent — using mask operations. Uses EDT for pairwise
distance computation (GPU-accelerated via cupy when available).
"""

from __future__ import annotations

import logging
import math

import numpy as np
from worlds.sws.spatial import compute_orientation as _compute_orientation

from worlds.sws.graph.model import (
    ObjectGraph,
    MapObject,
    SpatialEdge,
)

# Keys in the ``features`` dict that carry non-feature metadata rather than a
# list of OSM / CityRefer features. ``build_object_graph`` skips them.
_NON_FEATURE_KEYS: frozenset[str] = frozenset(
    {"bbox", "georef", "_tile_name", "nlcd_zones"}
)

_DILATION_STRUCT = np.ones((3, 3), dtype=bool)  # 1-cell dilation in all 8 directions


def _extract_tags(feat: dict) -> dict[str, str]:
    """Extract metadata tags from a feature dict using a blocklist.

    Keeps all OSM tags except known-noise prefixes (tiger_, addr_,
    turn_lanes, cycleway_, etc.) so the LLM can reason about bridge
    names, layers, tunnels, and other spatial properties without us
    needing to anticipate every useful tag.
    """
    _SKIP_KEYS = {
        "cells",
        "cell",
        "centroid_row",
        "centroid_col",
        "centroid_lat",
        "centroid_lon",
        "lat",
        "lon",
        "orientation",
        "name",  # stored separately on MapObject
        "descriptions",  # stored on MapObject.descriptions, not in tags
        "cityref_id",  # explicitly added to tags below; skip generic scrape
        "object_type",
        "altitude_m",
        "height_m",
    }
    _BLOCK_PREFIXES = (
        "tiger_",
        "addr_",
        "turn_lanes",
        "lanes_",
        "cycleway_",
        "parking_",
        "sidewalk_",
        "payment_",
        "contact_",
        "brand_",
        "operator_",
        "heritage_",
        "nrhp_",
        "check_date",
        "source_",
        "gnis_",
        "coa_",
        "name_",
        "opening_hours",
        "maxspeed_",
        "maxheight_",
        "maxweight_",
        "diet_",
        "generator_",
        "building_",
        "roof_",
    )
    _BLOCK_EXACT = {
        "group",
        "pois",
        "source_geometry",
        "source",
        "fixme",
        "note",
        "survey_point",
        "wikidata",
        "wikimedia_commons",
        "wikipedia",
        "phone",
        "fax",
        "email",
        "website",
        "website_menu",
        "image",
        "smoking",
        "internet_access",
        "internet_access_fee",
        "indoor_seating",
        "outdoor_seating",
        "lgbtq",
        "rooms",
        "beds",
        "min_age",
        "max_age",
        "lane_markings",
        "oneway_bicycle",
    }

    tags: dict[str, str] = {}
    for key, val in feat.items():
        if val is None or key in _SKIP_KEYS or key in _BLOCK_EXACT:
            continue
        if any(key.startswith(p) for p in _BLOCK_PREFIXES):
            continue
        if isinstance(val, str):
            tags[key] = val
        elif isinstance(val, list):
            unique = sorted({v for v in val if isinstance(v, str) and v})
            if unique:
                tags[key] = ",".join(unique)
    return tags


def _get_cells(feat: dict) -> list[list[int]]:
    """Get cell coordinates from a feature."""
    if "cells" in feat:
        return feat["cells"]
    if "cell" in feat:
        return [feat["cell"]]
    return []


def _compute_bbox(cells: list[list[int]]) -> tuple[int, int, int, int]:
    """Compute bounding box from cell list."""
    arr = np.array(cells)
    return (
        int(arr[:, 0].min()),
        int(arr[:, 1].min()),
        int(arr[:, 0].max()),
        int(arr[:, 1].max()),
    )


def _build_node(
    fid: str, class_name: str, feat: dict, *, cell_size_m: float
) -> MapObject | None:
    """Build a MapObject from a feature dict. Returns None if no cells."""
    cells = _get_cells(feat)
    if not cells:
        return None

    arr = np.array(cells)

    # Use precomputed centroid if available
    if "centroid_row" in feat and "centroid_col" in feat:
        centroid = (int(round(feat["centroid_row"])), int(round(feat["centroid_col"])))
    else:
        centroid = (int(round(arr[:, 0].mean())), int(round(arr[:, 1].mean())))

    angle, confidence = _compute_orientation(arr[:, 0], arr[:, 1])

    # Read pre-computed WGS84 centroid if available
    geo = None
    if "centroid_lat" in feat and "centroid_lon" in feat:
        geo = (feat["centroid_lat"], feat["centroid_lon"])
    elif "lat" in feat and "lon" in feat:  # POIs use lat/lon directly
        geo = (feat["lat"], feat["lon"])

    descriptions_raw = feat.get("descriptions") or []
    descriptions = [str(d) for d in descriptions_raw if d]

    tags = _extract_tags(feat)
    # CityRefer features carry these as scalar fields; surface them as tags
    # so downstream code can read them without a special-case schema check.
    if "cityref_id" in feat and feat["cityref_id"] is not None:
        tags["cityref_id"] = str(feat["cityref_id"])
    if "object_type" in feat and feat["object_type"]:
        tags.setdefault("object_type", str(feat["object_type"]))
    if "altitude_m" in feat and feat["altitude_m"] is not None:
        tags["altitude_m"] = f"{float(feat['altitude_m']):.3f}"
    if "height_m" in feat and feat["height_m"] is not None:
        tags["height_m"] = f"{float(feat['height_m']):.3f}"

    return MapObject(
        id=fid,
        class_name=class_name,
        name=feat.get("name"),
        tags=tags,
        centroid=centroid,
        bbox=_compute_bbox(cells),
        cell_count=len(cells),
        orientation=angle,
        orientation_confidence=confidence,
        geo=geo,
        area_m2=float(len(cells)) * float(cell_size_m) * float(cell_size_m),
        descriptions=descriptions,
        cells=arr.astype(np.int32, copy=False),
    )


def build_object_graph(
    features: dict,
    *,
    cell_size_m: float,
    grid_shape: tuple[int, int] = (400, 400),
) -> ObjectGraph:
    """Build a spatial relationship graph from features.json data.

    Emits **canonical** edges only: ``contains``, ``overlaps``, ``adjacent``.
    Each carries ``centroid_distance_m``; ``overlaps`` adds
    ``overlap_fraction``; ``adjacent`` adds AVS direction + confidence.

    Centroid-distance proximity queries (the prior ``relation=None`` edges)
    go through :meth:`world_state.graph.model.ObjectGraph.proximity`, which
    builds a lazy KD-tree over node centroids on first call. The model's
    ``get_feature_context(within_m=...)`` tool routes through that API per
    call, so the radius is chosen at query time.

    Uses EDT for pairwise distance computation (GPU-accelerated via cupy
    when available).
    """
    from scipy.ndimage import distance_transform_edt as _cpu_edt

    # Try cupy for GPU-accelerated EDT
    _gpu_edt = None
    _cp = None
    try:
        from cupyx.scipy.ndimage import distance_transform_edt as _cupy_edt
        import cupy as _cupy

        # Verify GPU is available
        _cupy.cuda.runtime.getDeviceCount()
        _gpu_edt = _cupy_edt
        _cp = _cupy
        logging.info("GPU EDT available (cupy)")
    except Exception:
        logging.info("GPU EDT unavailable, using CPU scipy")

    # Mutable holder so the inner function can disable GPU on first failure.
    _gpu_state: dict = {"edt": _gpu_edt, "cp": _cp}

    def _edt(mask: np.ndarray) -> np.ndarray:
        """Compute EDT, GPU if available; fall back to CPU on JIT/runtime errors."""
        gpu_fn = _gpu_state["edt"]
        cp_mod = _gpu_state["cp"]
        if gpu_fn is not None and cp_mod is not None:
            try:
                result = gpu_fn(cp_mod.asarray(mask))
                return cp_mod.asnumpy(result)
            except Exception as e:
                # Common in dev envs: cupy installed but CUDA dev headers
                # (cuda_fp16.h) missing → JIT compilation fails. Disable GPU
                # path for the rest of this call so we don't retry every mask.
                logging.warning("GPU EDT failed (%s), falling back to CPU", e)
                _gpu_state["edt"] = None
        out = _cpu_edt(mask)
        return out if isinstance(out, np.ndarray) else out[0]  # type: ignore[index]

    H, W = grid_shape

    # 1. Build nodes and masks
    nodes: dict[str, MapObject] = {}
    cell_lists: dict[str, list[list[int]]] = {}
    masks: dict[str, np.ndarray] = {}  # bool masks on (H, W) grid

    for class_name, feats in features.items():
        if class_name in _NON_FEATURE_KEYS:
            continue
        if not isinstance(feats, list):
            continue
        for i, feat in enumerate(feats):
            if not isinstance(feat, dict):
                continue
            # CityRefer features carry a stable dataset object id. Prefer
            # `cityref_<id>` so the dataset's reference (used by episodes'
            # ``object_ids``) is the canonical handle through the graph.
            # OSM-shaped features fall back to ``<class>_<i>``.
            cityref_id = feat.get("cityref_id")
            if cityref_id is not None:
                # str form supports block-namespaced ids in the city-level
                # aggregate (``birmingham_block_0_3``); int is the legacy
                # per-block shape. Both pass through unchanged.
                if isinstance(cityref_id, str):
                    fid = f"cityref_{cityref_id}"
                else:
                    fid = f"cityref_{int(cityref_id)}"
            else:
                fid = f"{class_name}_{i}"
            node = _build_node(fid, class_name, feat, cell_size_m=cell_size_m)
            if node is not None:
                if class_name == "buildings" and not node.name:
                    node.name = f"Building [{fid}]"
                nodes[fid] = node
                cells = _get_cells(feat)
                cell_lists[fid] = cells
                mask = np.zeros((H, W), dtype=bool)
                for r, c in cells:
                    if 0 <= r < H and 0 <= c < W:
                        mask[r, c] = True
                masks[fid] = mask

    fids = list(nodes.keys())
    n = len(fids)
    logging.info("Building graph: %d features", n)

    # 2. Precompute all EDTs (GPU-accelerated)
    edts: dict[str, np.ndarray] = {}
    for fid in fids:
        edts[fid] = _edt(~masks[fid])
    logging.info("EDTs computed for %d features", n)

    # 4. Precompute np.where for all masks (avoid redundant calls in inner loop)
    mask_indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cell_arrays: dict[str, np.ndarray] = {}
    for fid in fids:
        r, c = np.where(masks[fid])
        mask_indices[fid] = (r, c)
        cell_arrays[fid] = np.array(cell_lists[fid], dtype=float)

    # 5. Precompute dilated masks for adjacency (1-cell dilation in all 8 dirs)
    from scipy.ndimage import binary_dilation

    dilated_masks: dict[str, np.ndarray] = {}
    for fid in fids:
        dilated_masks[fid] = binary_dilation(masks[fid], structure=_DILATION_STRUCT)
    logging.info("Dilated masks computed for %d features", n)

    # 6. Compute edges — single code path.
    #
    # Every bake goes through the GPU streamed-matmul + vectorised
    # columnar emission. cupy is a hard requirement; other GPU tenants
    # share the box but we pin ``CUDA_VISIBLE_DEVICES`` upstream so the
    # bake sees headroom. Falling through to a Python pair loop was the
    # source of 0-edges / "fast for mosaics, slow for per-block" drift.
    edges: dict[str, list[SpatialEdge]] = {fid: [] for fid in nodes}
    n_pairs_total = n * (n - 1) // 2
    logging.info("Computing edges for %d pairs", n_pairs_total)

    _build_edges_gpu_streamed(
        fids=fids,
        nodes=nodes,
        masks=masks,
        dilated_masks=dilated_masks,
        edges=edges,
        cell_size_m=cell_size_m,
    )

    # Per-class object sets O_n^{(c)}.
    objects_by_class: dict[str, dict[str, MapObject]] = {}
    for fid, node in nodes.items():
        objects_by_class.setdefault(node.class_name, {})[fid] = node

    # GPU emission left prebuilt columns under a sentinel key. Stash them
    # on the ObjectGraph so ``save_graph`` writes the binary form without
    # materialising SpatialEdge objects; ``edges`` stays a dict of empty
    # lists so in-memory consumers use the LazyEdgeDict on load.
    columns: dict | None = edges.pop("__columns__", None)  # type: ignore[arg-type,assignment]
    if columns is None:
        raise RuntimeError(
            "build_object_graph: GPU edge build did not produce columns. "
            "Ensure cupy + CUDA env are visible (CUDA_VISIBLE_DEVICES, "
            "LD_LIBRARY_PATH with libcublas*.so.12, CPATH with cuda_fp16.h)."
        )
    total_edges = int(columns["src"].shape[0])
    logging.info("Graph complete: %d nodes, %d edges (columnar)", n, total_edges)
    graph = ObjectGraph(
        nodes=nodes,
        edges={fid: [] for fid in nodes},
        cell_size_m=float(cell_size_m),
        objects_by_class=objects_by_class,
    )
    graph.__dict__["_edge_columns"] = columns
    return graph


def _build_edges_gpu_streamed(
    *,
    fids: list[str],
    nodes: dict[str, MapObject],
    masks: dict[str, np.ndarray],
    dilated_masks: dict[str, np.ndarray],
    edges: dict[str, list[SpatialEdge]],
    cell_size_m: float,
) -> None:
    """GPU streamed-matmul + vectorised columnar emission — single code path.

    All pairwise mask overlaps, adjacency checks, centroid distances, and
    centroid directions come out of two tile-streamed ``uint8 → fp32``
    matmuls on cupy, followed by vectorised numpy emission straight into
    ``_edge_columns``. Raises if cupy isn't importable.
    """
    import time as _time

    n = len(fids)

    if n < 2:
        # Zero or one feature: no pairs to emit. Produce the same empty
        # columns the vectorised path would so downstream save / load
        # works identically.
        edges["__columns__"] = {  # type: ignore[assignment]
            "fids": fids,
            "src": np.empty((0,), dtype=np.int32),
            "dst": np.empty((0,), dtype=np.int32),
            "relation": np.empty((0,), dtype=np.int8),
            "cent_dir": np.empty((0,), dtype=np.int8),
            "avs_dir": np.empty((0,), dtype=np.int8),
            "avs_conf": np.empty((0,), dtype=np.float32),
            "cent_dist_m": np.empty((0,), dtype=np.float32),
            "overlap_frac": np.empty((0,), dtype=np.float32),
            "avs_dist_m": np.empty((0,), dtype=np.float32),
        }
        logging.info("  GPU edge build: n=%d, skipping (no pairs)", n)
        return

    try:
        import cupy as cp
    except Exception:  # noqa: BLE001 — GPU optional; numpy fallback below
        cp = None

    H, W = next(iter(masks.values())).shape
    hw = H * W
    logging.info(
        "  GPU edge build: n=%d, grid=%dx%d (%.1f MB mask stack)", n, H, W, n * hw / 1e6
    )

    # Masks live persistently on CPU as uint8; only small row-chunks are
    # uploaded for each matmul tile. This keeps the GPU working-set
    # bounded so a shared GPU (a co-resident inference server eating
    # tens of GB) still has the ~1 GB headroom we need.
    t0 = _time.monotonic()
    M_host = np.empty((n, hw), dtype=np.uint8)
    Md_host = np.empty((n, hw), dtype=np.uint8)
    centroids_host = np.empty((n, 2), dtype=np.float32)
    cell_counts_host = np.empty((n,), dtype=np.int64)
    for i, fid in enumerate(fids):
        M_host[i] = masks[fid].reshape(-1).astype(np.uint8)
        Md_host[i] = dilated_masks[fid].reshape(-1).astype(np.uint8)
        centroids_host[i, 0] = float(nodes[fid].centroid[0])
        centroids_host[i, 1] = float(nodes[fid].centroid[1])
        cell_counts_host[i] = int(nodes[fid].cell_count)
    logging.info("  built host mask stacks in %.2fs", _time.monotonic() - t0)

    def _streamed_matmul(A_host: np.ndarray, B_host: np.ndarray) -> np.ndarray:
        """Compute A @ B.T as int32 with CPU-persistent operands.

        Row chunks are uploaded to the GPU, matmul is done on-device,
        result tiles are written back to a CPU-side int32 output. Peak
        GPU memory is bounded by 2 * chunk * HW * 4 bytes.
        """
        rows = A_host.shape[0]
        cols = B_host.shape[0]
        out = np.empty((rows, cols), dtype=np.int32)
        chunk = 512
        # GPU when available; on absence or any cupy failure (init/OOM), fall
        # back to an exact-integer numpy matmul. Binary {0,1} masks at CityNav
        # grid scale stay well under fp32's 2**24 exact-integer ceiling, so the
        # GPU fp32 and CPU int32 paths are bit-identical.
        use_gpu = cp is not None
        for i_start in range(0, rows, chunk):
            i_end = min(i_start + chunk, rows)
            for j_start in range(0, cols, chunk):
                j_end = min(j_start + chunk, cols)
                if use_gpu:
                    try:
                        A_chunk = cp.asarray(A_host[i_start:i_end]).astype(cp.float32)
                        B_chunk = cp.asarray(B_host[j_start:j_end]).astype(cp.float32)
                        out[i_start:i_end, j_start:j_end] = cp.asnumpy(
                            (A_chunk @ B_chunk.T).astype(cp.int32)
                        )
                        del A_chunk, B_chunk
                        cp.get_default_memory_pool().free_all_blocks()
                        continue
                    except Exception as exc:  # noqa: BLE001
                        logging.warning(
                            "edge matmul: GPU path failed (%s); exact-integer "
                            "numpy fallback for the rest of this bake", exc
                        )
                        use_gpu = False
                a = A_host[i_start:i_end].astype(np.int32)
                b = B_host[j_start:j_end].astype(np.int32)
                out[i_start:i_end, j_start:j_end] = (a @ b.T).astype(np.int32)
        return out

    t0 = _time.monotonic()
    overlap_h = _streamed_matmul(M_host, M_host)
    logging.info("  overlap matmul in %.2fs", _time.monotonic() - t0)

    t0 = _time.monotonic()
    dilated_overlap_h = _streamed_matmul(Md_host, M_host)
    logging.info("  dilated matmul in %.2fs", _time.monotonic() - t0)
    del Md_host
    M_host = None  # host mask stack no longer needed after matmuls

    # Centroid distance + direction (both in grid cells). Centroids are
    # tiny — compute these on CPU to avoid any further GPU allocations.
    t0 = _time.monotonic()
    diff_h = centroids_host[:, None, :] - centroids_host[None, :, :]  # (n, n, 2)
    cent_dist_cells_h = np.linalg.norm(diff_h, axis=2)  # (n, n)
    cent_dist_h = cent_dist_cells_h.astype(np.float32) * float(cell_size_m)
    dr_h = (-diff_h[..., 0]).astype(np.float32)
    dc_h = (-diff_h[..., 1]).astype(np.float32)
    logging.info("  centroid geom in %.2fs", _time.monotonic() - t0)

    # Derive the (n, n) adjacency boolean on CPU.
    adj_h = (overlap_h == 0) & (dilated_overlap_h > 0)
    del dilated_overlap_h, diff_h, cent_dist_cells_h

    # Vectorised edge emission. Build numpy columns (src, dst, relation,
    # directions, distances) directly from the dense pair tables — no
    # Python SpatialEdge construction during bake. Each upper-triangle
    # pair emits two rows (i->j and j->i) with direction flipped.
    t0 = _time.monotonic()
    iu, ju = np.triu_indices(n, k=1)
    n_pairs = int(iu.shape[0])
    overlap_pairs = overlap_h[iu, ju]
    adj_pairs = adj_h[iu, ju]
    cent_dist_pairs = cent_dist_h[iu, ju]
    dr_pairs = dr_h[iu, ju]
    dc_pairs = dc_h[iu, ju]
    ca_pairs = cell_counts_host[iu]
    cb_pairs = cell_counts_host[ju]

    # Emit ONLY canonical edges (contains / overlaps / adjacent). The
    # prior behaviour kept disjoint pairs within a ``distance_cutoff_m``
    # as ``relation=null`` proximity edges, which produced O(N²) edges on
    # dense tiles and overflowed the resolver's tool surface. Centroid-
    # distance queries now go through ``ObjectGraph.proximity()`` over a
    # lazy KD-tree, hit per-call by ``get_feature_context(within_m=...)``.
    is_overlap = overlap_pairs > 0
    is_adjacent = (~is_overlap) & adj_pairs
    is_disjoint = (~is_overlap) & (~is_adjacent)
    keep = is_overlap | is_adjacent

    iu = iu[keep]
    ju = ju[keep]
    overlap_pairs = overlap_pairs[keep]
    adj_pairs = adj_pairs[keep]
    cent_dist_pairs = cent_dist_pairs[keep]
    dr_pairs = dr_pairs[keep]
    dc_pairs = dc_pairs[keep]
    ca_pairs = ca_pairs[keep]
    cb_pairs = cb_pairs[keep]
    is_overlap = is_overlap[keep]
    is_adjacent = is_adjacent[keep]
    is_disjoint = is_disjoint[keep]
    n_kept = int(iu.shape[0])
    logging.info(
        "  edge filter: kept %d / %d pairs (%d overlap, %d adjacent, %d disjoint)",
        n_kept,
        n_pairs,
        int(is_overlap.sum()),
        int(is_adjacent.sum()),
        int(is_disjoint.sum()),
    )

    # Per-pair direction from i -> j (row delta positive = south,
    # col delta positive = east) via vectorised atan2.
    angle_ij = np.arctan2(-dr_pairs, dc_pairs)
    bucket_ij = np.mod(np.rint(angle_ij / (math.pi / 4)).astype(np.int16), 8)
    bucket_ji = np.mod(bucket_ij + 4, 8)  # opposite cardinal

    # Relation code (binary-io encoding): 0=None 1=contains 2=overlaps 3=adjacent.
    # Contains only applies on overlap pairs: when overlap == min(ca, cb).
    mutual_contain = (
        is_overlap & (overlap_pairs == ca_pairs) & (overlap_pairs == cb_pairs)
    )
    a_contains_b = is_overlap & (~mutual_contain) & (overlap_pairs == cb_pairs)
    b_contains_a = is_overlap & (~mutual_contain) & (overlap_pairs == ca_pairs)
    partial_overlap = is_overlap & (~mutual_contain) & (~a_contains_b) & (~b_contains_a)

    # Forward (i -> j) and reverse (j -> i) edge codes.
    # 0 means "no canonical relation in this direction" — Phase 2 drops
    # those before emission so storage carries only 1/2/3 entries.
    # Asymmetric contains keeps the side that has the named relation
    # (a_contains_b -> rel_ij=1; b_contains_a -> rel_ji=1) and skips the
    # other half via per-direction keep masks below.
    rel_ij = np.zeros(n_kept, dtype=np.int8)
    rel_ij[a_contains_b] = 1
    rel_ij[mutual_contain] = 1
    rel_ij[partial_overlap] = 2
    rel_ij[is_adjacent] = 3
    rel_ji = np.zeros(n_kept, dtype=np.int8)
    rel_ji[b_contains_a] = 1
    rel_ji[mutual_contain] = 1
    rel_ji[partial_overlap] = 2
    rel_ji[is_adjacent] = 3
    keep_ij = rel_ij != 0
    keep_ji = rel_ji != 0

    # Centroid direction: unset (-1) on contains (either direction), 8-cardinal bucket otherwise.
    cent_dir_ij = np.where(
        a_contains_b | mutual_contain, np.int8(-1), bucket_ij.astype(np.int8)
    )
    cent_dir_ji = np.where(
        b_contains_a | mutual_contain, np.int8(-1), bucket_ji.astype(np.int8)
    )

    # AVS direction + confidence: populated on adjacent and disjoint edges; -1 on overlap/contains.
    avs_active = is_adjacent | is_disjoint
    avs_dir_ij = np.where(avs_active, bucket_ij.astype(np.int8), np.int8(-1))
    avs_dir_ji = np.where(avs_active, bucket_ji.astype(np.int8), np.int8(-1))
    avs_conf_ij = np.where(avs_active, np.float32(1.0), np.float32(np.nan))
    avs_conf_ji = avs_conf_ij.copy()

    # Distances
    cent_dist_arr = np.round(cent_dist_pairs.astype(np.float32), 1)
    # overlap fraction: NaN unless partial overlap
    overlap_smaller = np.minimum(ca_pairs, cb_pairs).astype(np.float32)
    overlap_frac_arr = np.where(
        partial_overlap & (overlap_smaller > 0),
        np.round(
            overlap_pairs.astype(np.float32) / np.maximum(overlap_smaller, 1e-9), 3
        ),
        np.float32(np.nan),
    )
    # avs distance: only set on disjoint pairs (mirrors prior loop's approximation)
    avs_dist_arr = np.where(is_disjoint, cent_dist_arr, np.float32(np.nan))

    # Concatenate forward + reverse to produce the on-disk edge columns.
    # ``keep_ij`` / ``keep_ji`` drop the half of an asymmetric contains
    # pair that would otherwise carry rel=0 (no canonical name in that
    # direction) so storage remains canonical-only.
    src_all = np.concatenate([iu[keep_ij], ju[keep_ji]]).astype(np.int32)
    dst_all = np.concatenate([ju[keep_ij], iu[keep_ji]]).astype(np.int32)
    rel_all = np.concatenate([rel_ij[keep_ij], rel_ji[keep_ji]])
    cent_dir_all = np.concatenate([cent_dir_ij[keep_ij], cent_dir_ji[keep_ji]])
    avs_dir_all = np.concatenate([avs_dir_ij[keep_ij], avs_dir_ji[keep_ji]])
    avs_conf_all = np.concatenate([avs_conf_ij[keep_ij], avs_conf_ji[keep_ji]])
    cent_dist_all = np.concatenate([cent_dist_arr[keep_ij], cent_dist_arr[keep_ji]])
    overlap_frac_all = np.concatenate(
        [overlap_frac_arr[keep_ij], overlap_frac_arr[keep_ji]]
    )
    avs_dist_all = np.concatenate([avs_dist_arr[keep_ij], avs_dist_arr[keep_ji]])

    # Stash the columns on the caller's edges dict — a sentinel key that
    # ``build_object_graph`` picks up to skip the CPU-path re-materialisation
    # and drive ``save_graph_binary_from_columns`` directly.
    edges["__columns__"] = {  # type: ignore[assignment]
        "fids": fids,
        "src": src_all,
        "dst": dst_all,
        "relation": rel_all,
        "cent_dir": cent_dir_all,
        "avs_dir": avs_dir_all,
        "avs_conf": avs_conf_all,
        "cent_dist_m": cent_dist_all,
        "overlap_frac": overlap_frac_all,
        "avs_dist_m": avs_dist_all,
    }
    logging.info(
        "  emitted %d edges (columnar, no SpatialEdge alloc) in %.2fs",
        int(src_all.shape[0]),
        _time.monotonic() - t0,
    )
