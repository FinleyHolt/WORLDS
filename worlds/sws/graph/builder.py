"""Feature graph construction from tile features.

Computes three topological primitives between features (contains,
overlaps, and adjacent) using mask operations. Uses EDT for pairwise
distance computation (GPU-accelerated via cupy when available).
"""

from __future__ import annotations

import logging

import numpy as np
from worlds.sws.spatial import compute_orientation as _compute_orientation

from worlds.sws.graph.edge_ops import emit_edge_columns, empty_edge_columns
from worlds.sws.graph.model import (
    ObjectGraph,
    MapObject,
    SpatialEdge,
)

# Keys in the ``features`` dict that carry non-feature metadata (not a
# list of OSM features). Every reader of a features dict skips them.
NON_FEATURE_KEYS: frozenset[str] = frozenset(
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
        # CityRefer's object-record fields: the answer key's, never a node's.
        "descriptions",
        "cityref_id",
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

    tags = _extract_tags(feat)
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

    Centroid-distance proximity queries go through
    :meth:`worlds.sws.graph.model.ObjectGraph.proximity`, which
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
        if class_name in NON_FEATURE_KEYS:
            continue
        if not isinstance(feats, list):
            continue
        for i, feat in enumerate(feats):
            if not isinstance(feat, dict):
                continue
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

    # 6. Compute edges; single code path.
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
    """GPU streamed-matmul + vectorised columnar emission; single code path.

    All pairwise mask overlaps, adjacency checks, centroid distances, and
    centroid directions come out of two tile-streamed ``uint8 → fp32``
    matmuls on cupy, followed by vectorised numpy emission straight into
    ``_edge_columns``. Raises if cupy isn't importable.
    """
    import time as _time

    n = len(fids)

    if n < 2:
        # Zero or one feature: no pairs to emit; the empty columns
        # ``edge_ops`` emits, so downstream save / load works identically.
        edges["__columns__"] = {"fids": fids, **empty_edge_columns()}  # type: ignore[assignment]
        logging.info("  GPU edge build: n=%d, skipping (no pairs)", n)
        return

    try:
        import cupy as cp
    except Exception:  # GPU optional; numpy fallback below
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
                    except Exception as exc:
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
    M_host = None  # free the host mask stack; the matmuls above are its last use

    # Every touching pair (i < j), classified and emitted by ``edge_ops``,
    # the one rule table the runtime upsert also emits through. A pair
    # whose dilation misses the other footprint is disjoint, so dropping it
    # here drops nothing ``emit_edge_columns`` would keep.
    t0 = _time.monotonic()
    iu, ju = np.triu_indices(n, k=1)
    touching = dilated_overlap_h[iu, ju] > 0
    iu, ju = iu[touching], ju[touching]
    # The centroid offset i -> j, as the negated (c_i - c_j) the dense
    # build has always taken (a coincident pair's offset is -0.0).
    dr = -(centroids_host[iu, 0] - centroids_host[ju, 0])
    dc = -(centroids_host[iu, 1] - centroids_host[ju, 1])
    columns = emit_edge_columns(
        src_idx=iu,
        dst_idx=ju,
        overlap=overlap_h[iu, ju],
        dilated_hit=dilated_overlap_h[iu, ju],
        ca=cell_counts_host[iu],
        cb=cell_counts_host[ju],
        dr=dr,
        dc=dc,
        cent_dist_m=np.sqrt(dr * dr + dc * dc) * np.float32(cell_size_m),
        emit_reverse=True,
    )
    del overlap_h, dilated_overlap_h

    # Stash the columns on the caller's edges dict via a sentinel key that
    # ``build_object_graph`` picks up to skip the CPU-path re-materialisation
    # and drive ``save_graph_binary_from_columns`` directly.
    edges["__columns__"] = {"fids": fids, **columns}  # type: ignore[assignment]
    logging.info(
        "  emitted %d edges from %d touching pairs in %.2fs",
        int(columns["src"].shape[0]),
        int(iu.shape[0]),
        _time.monotonic() - t0,
    )
