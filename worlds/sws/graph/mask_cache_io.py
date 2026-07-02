"""Persist the runtime ``MaskCache`` as a per-tile sidecar.

An episode ends with a MaskCache that holds every prebake mask plus every
runtime detected-node mask (as a flat N×HW uint8 stack, plus the 3x3
dilation stack). Rebuilding that from scratch at session start takes
~400 ms on birmingham_block_0; persisting it cuts startup latency and
lets successive runs reuse the accumulated detection history.

Schema guard: every sidecar carries ``schema_version``, ``grid_shape``, a
SHA of the current ``_DILATION_STRUCT``, and a SHA of the loaded graph's
``fid`` list. On load, any mismatch triggers a warning and the caller
falls back to the in-process rebuild. Stale sidecars never silently bind
to a newer graph.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from worlds.sws.graph.mask_cache import (
    _DILATION_STRUCT,
    MaskCache,
)
from worlds.sws.graph.model import ObjectGraph

log = logging.getLogger("mask_cache_io")

SCHEMA_VERSION = 1


def _dilation_struct_hash() -> str:
    return hashlib.sha256(_DILATION_STRUCT.tobytes()).hexdigest()


def _graph_fid_hash(fids: list[str]) -> str:
    return hashlib.sha256("|".join(fids).encode("utf-8")).hexdigest()


def _sidecar_path(path_stem: str) -> str:
    return f"{path_stem}_mask_cache.npz"


def save_mask_cache(path_stem: str, cache: MaskCache) -> str:
    """Write ``cache`` to ``{path_stem}_mask_cache.npz`` with schema guards.

    Trims to the logical row count (``cache._n``); the capacity buffer's
    trailing rows never land on disk.
    """
    path = _sidecar_path(path_stem)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fids_arr = np.array(cache.fids, dtype=object)
    np.savez_compressed(
        path,
        schema_version=np.int32(SCHEMA_VERSION),
        grid_shape=np.array([cache.grid_shape[0], cache.grid_shape[1]], dtype=np.int32),
        dilation_struct_hash=np.str_(_dilation_struct_hash()),
        graph_fid_hash=np.str_(_graph_fid_hash(cache.fids)),
        M=cache._M,
        Md=cache._Md,
        centroids=cache.centroids,
        cell_counts=cache.cell_counts,
        fids=fids_arr,
    )
    return path


def load_mask_cache(
    path_stem: str,
    graph: ObjectGraph,
    *,
    expected_grid_shape: tuple[int, int] | None = None,
) -> MaskCache | None:
    """Load a co-located ``_mask_cache.npz`` sidecar if hashes match.

    ``graph`` is the freshly loaded graph; we validate that the sidecar's
    cached fid order matches the graph's current node set *before*
    attaching. Any schema_version / grid_shape / dilation_struct /
    graph_fid mismatch logs a warning and returns ``None`` so the caller
    falls back to rebuilding in-process.
    """
    path = _sidecar_path(path_stem)
    if not os.path.exists(path):
        return None

    try:
        data = np.load(path, allow_pickle=True)
    except Exception as e:
        log.warning("mask cache load failed (%s): %s", path, e)
        return None

    schema = int(data.get("schema_version", 0))
    if schema != SCHEMA_VERSION:
        log.warning(
            "mask cache %s schema_version=%d != %d; skipping sidecar",
            path,
            schema,
            SCHEMA_VERSION,
        )
        return None

    grid = tuple(int(v) for v in data["grid_shape"])
    if expected_grid_shape is not None and grid != expected_grid_shape:
        log.warning(
            "mask cache %s grid_shape=%s != %s; skipping sidecar",
            path,
            grid,
            expected_grid_shape,
        )
        return None

    saved_dilation = str(data["dilation_struct_hash"])
    if saved_dilation != _dilation_struct_hash():
        log.warning("mask cache %s dilation struct changed; rebuilding", path)
        return None

    saved_fids = [str(x) for x in data["fids"]]
    if _graph_fid_hash(saved_fids) != str(data["graph_fid_hash"]):
        log.warning("mask cache %s fid hash corrupt; skipping sidecar", path)
        return None

    # Validate the sidecar's fids against the loaded graph's prebake nodes.
    graph_prebake_fids = [
        fid
        for fid, node in graph.nodes.items()
        if getattr(node, "provenance", "prebaked") == "prebaked"
    ]
    # Sidecar carries prebake fids followed by detected fids (insertion
    # order). Prefix must match the graph's prebake set exactly.
    if saved_fids[: len(graph_prebake_fids)] != graph_prebake_fids:
        log.warning(
            "mask cache %s prebake fid prefix differs from graph; rebuilding",
            path,
        )
        return None

    M = np.asarray(data["M"], dtype=np.uint8)
    Md = np.asarray(data["Md"], dtype=np.uint8)
    centroids = np.asarray(data["centroids"], dtype=np.float32)
    cell_counts = np.asarray(data["cell_counts"], dtype=np.int64)
    if not (
        M.shape[0]
        == Md.shape[0]
        == centroids.shape[0]
        == cell_counts.shape[0]
        == len(saved_fids)
    ):
        log.warning("mask cache %s row counts disagree; skipping sidecar", path)
        return None

    # Only restore rows whose fids exist in the freshly loaded graph.
    # Runtime-detected rows from a prior episode's sidecar are dropped —
    # the graph those were linked to isn't the one we just loaded, and
    # keeping them would cause fresh-track upserts to collide on
    # ``detected_N`` fids that aren't in ``graph.nodes``.
    node_set = set(graph.nodes.keys())
    kept_idx: list[int] = [i for i, fid in enumerate(saved_fids) if fid in node_set]
    n_kept = len(kept_idx)
    n_dropped = len(saved_fids) - n_kept
    if n_kept == 0:
        log.warning(
            "mask cache %s has no rows that match current graph nodes; "
            "rebuilding from scratch",
            path,
        )
        return None

    H, W = grid
    cache = MaskCache(
        grid_shape=(H, W),
        cell_size_m=float(graph.cell_size_m),
        initial_capacity=max(64, n_kept * 2),
    )
    for dst, src in enumerate(kept_idx):
        fid = saved_fids[src]
        cache._fid_to_idx[fid] = dst
        cache._M_buf[dst] = M[src]
        cache._Md_buf[dst] = Md[src]
        cache._centroids_buf[dst] = centroids[src]
        cache._cell_counts_buf[dst] = cell_counts[src]
    cache.fids = [saved_fids[i] for i in kept_idx]
    cache._n = n_kept
    graph.__dict__["_mask_cache"] = cache
    log.info(
        "mask cache loaded from %s (%d rows kept, %d dropped as non-graph)",
        path,
        n_kept,
        n_dropped,
    )
    return cache
