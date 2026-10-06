"""Shared edge construction primitives; one rule table for bake and runtime.

The tile bake in :mod:`worlds.sws.graph.builder` and runtime upsert in
:mod:`worlds.sws.graph.runtime` both produce edges via the same rule
table: overlap + dilation counts classified into contains / overlaps /
adjacent / None, cardinal bucketing from (dr, dc), AVS direction on
adjacent+disjoint only, overlap_fraction on partial overlaps. This module
holds the single source of truth for:

* :func:`emit_edge_columns` : vectorised relation classification plus
  columnar edge emission, wire-compatible with the bake's binary format.
* :func:`sparse_edges_for_rows` : incremental entry used by the runtime
  upserts. Scores rows against a :class:`CellIndex` of occupied cells and
  emits every touching pair once, with its reverse.

Importing this module points CuPy at the active env's CUDA headers and
runtime libraries and runs an advisory NVRTC probe-compile, so the GPU
bake (:mod:`worlds.sws.graph.builder`) finds a working CuPy and a
half-installed one surfaces at import rather than mid-bake.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np

from worlds.sws.graph.cell_index import CellIndex

log = logging.getLogger(__name__)


def _ensure_cupy_headers() -> None:
    """Prepend the active conda/micromamba env's CUDA headers onto CPATH
    so cupy's NVRTC JIT can find ``cuda_fp16.h``.

    Sets the header path in-process so callers don't need to source a
    shell helper before importing this module. Detection walks up from
    ``sys.executable`` looking for the standard
    ``targets/x86_64-linux/include/cuda_fp16.h`` layout the conda
    ``cuda-cudart-dev`` / ``cuda-nvrtc-dev`` packages drop.
    """
    existing = os.environ.get("CPATH", "")
    for entry in existing.split(os.pathsep):
        if entry and (Path(entry) / "cuda_fp16.h").is_file():
            return
    candidates: list[Path] = []
    exe = Path(sys.executable).resolve()
    for parent in [exe.parent, *exe.parents]:
        candidates.append(parent / "targets" / "x86_64-linux" / "include")
        if (parent / "envs").is_dir():
            for env in (parent / "envs").iterdir():
                candidates.append(env / "targets" / "x86_64-linux" / "include")
    inc_dir: Path | None = None
    for c in candidates:
        if (c / "cuda_fp16.h").is_file():
            inc_dir = c
            break
    if inc_dir is None:
        return
    inc_str = str(inc_dir)
    cuda_root = str(inc_dir.parent)
    sep = os.pathsep
    os.environ["CPATH"] = inc_str + (sep + existing if existing else "")
    for var in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        prev = os.environ.get(var, "")
        os.environ[var] = inc_str + (sep + prev if prev else "")
    if not os.environ.get("CUDA_PATH"):
        os.environ["CUDA_PATH"] = cuda_root
    nvcc_prev = os.environ.get("NVCC_PREPEND_FLAGS", "")
    flag = f"-I{inc_str}"
    if flag not in nvcc_prev:
        os.environ["NVCC_PREPEND_FLAGS"] = f"{flag} {nvcc_prev}" if nvcc_prev else flag


def _ensure_cupy_runtime_libs() -> None:
    """Preload CUDA runtime .so files shipped by PyPI ``nvidia-*-cu12`` wheels.

    The ``cuda_nvrtc`` / ``cuda_runtime`` / ``cublas`` wheels drop their .so
    files under ``site-packages/nvidia/<name>/lib/`` rather than on the
    system loader path, so a plain ``import cupy`` fails with
    ``OSError: libnvrtc.so.12: cannot open shared object file``. PyTorch
    handles this internally; CuPy does not. We dlopen each library by
    absolute path with ``RTLD_GLOBAL`` so subsequent CuPy ``dlopen()`` of
    the same SONAME finds the already-loaded image.
    """
    needed = (
        "libnvrtc.so.12",
        "libcudart.so.12",
        "libcublas.so.12",
        "libcublasLt.so.12",
    )
    for site in sys.path:
        if not site or "site-packages" not in site:
            continue
        for soname in needed:
            for hit in glob.glob(os.path.join(site, "nvidia", "*", "lib", soname)):
                try:
                    ctypes.CDLL(hit, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue
                break


_ensure_cupy_headers()
_ensure_cupy_runtime_libs()
try:
    import cupy as cp  # must follow the loader-path setup above
except Exception:  # GPU optional; the bake falls back to numpy
    cp = None  # type: ignore[assignment]

# Best-effort GPU warm-probe: a tiny NVRTC compile so a header-missing
# env surfaces early. ADVISORY ONLY: importing this module must NEVER
# allocate GPU memory fatally or hard-require a free device. A runner
# whose world-state ingest is serverized does no in-process cupy, yet it
# still imports this module (transitively, via worlds.sws.graph); when
# that runner is co-resident with a full GPU (e.g. a model-serving node) the probe
# would OOM on a 512-byte alloc and crash the whole process at import.
# The bake's matmul (``builder``) degrades to numpy on any cupy failure,
# so a failed probe is non-fatal: in-process callers fall back to CPU,
# serverized callers never touch cupy at all. ``_CUPY_PROBE_OK`` records
# the outcome for diagnostics.
_CUPY_PROBE_OK = False
try:
    if cp.cuda.runtime.getDeviceCount() >= 1:
        _probe_a = cp.asarray(np.ones((2, 2), dtype=np.uint8)).astype(cp.float32)
        _probe_b = cp.asarray(np.ones((2, 2), dtype=np.uint8)).astype(cp.float32)
        _ = cp.asnumpy((_probe_a @ _probe_b.T).astype(cp.int32))
        del _probe_a, _probe_b
        _CUPY_PROBE_OK = True
except Exception:  # advisory probe; real ops have a CPU fallback
    _CUPY_PROBE_OK = False

# The edge columns' encodings: the bake and the runtime upsert write them
# here, and ``io`` and the runtime read them back. A relation is a code (0
# is never emitted: the half of a pair with no canonical name in its
# direction is dropped); a direction is the index of its 45-degree bucket,
# counter-clockwise from east.
RELATION_CODES: dict[str, int] = {"contains": 1, "overlaps": 2, "adjacent": 3}
CODE_TO_RELATION: dict[int, str | None] = {0: None} | {
    code: name for name, code in RELATION_CODES.items()
}
CARDINAL_ORDER: tuple[str, ...] = (
    "east",
    "northeast",
    "north",
    "northwest",
    "west",
    "southwest",
    "south",
    "southeast",
)


# ---------------------------------------------------------------------------
# Vectorised relation classification and columnar emission
# ---------------------------------------------------------------------------


def empty_edge_columns() -> dict:
    """The edge columns of a graph with no edges, in the emitted dtypes."""
    return {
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


def emit_edge_columns(
    *,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    overlap: np.ndarray,
    dilated_hit: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    dr: np.ndarray,
    dc: np.ndarray,
    cent_dist_m: np.ndarray,
    emit_reverse: bool,
) -> dict:
    """Classify each (src, dst) pair and emit edge columns.

    Inputs are (P,) arrays where P is the pair count. ``src_idx`` / ``dst_idx``
    are indices into the caller's global fid table; ``overlap`` and
    ``dilated_hit`` are cell-count intersections; ``ca`` / ``cb`` are the
    source/target cell counts; ``dr`` / ``dc`` are (target_row - src_row)
    and (target_col - src_col) in grid cells.

    Emits canonical relations only (contains / overlaps / adjacent).
    Disjoint pairs are dropped; centroid-distance proximity flows through
    ``ObjectGraph.proximity()`` per call instead.

    When ``emit_reverse=True`` we also emit the reverse (dst -> src)
    edge for every kept pair, flipping cardinals via the +4 bucket rule
    and relation per the contains-asymmetric table.
    """
    is_overlap = overlap > 0
    is_adjacent = (~is_overlap) & (dilated_hit > 0)
    is_disjoint = (~is_overlap) & (~is_adjacent)
    keep = is_overlap | is_adjacent

    if not np.any(keep):
        return empty_edge_columns()

    src_idx = src_idx[keep]
    dst_idx = dst_idx[keep]
    overlap = overlap[keep]
    cent_dist_m = cent_dist_m[keep]
    dr = dr[keep]
    dc = dc[keep]
    ca = ca[keep]
    cb = cb[keep]
    is_overlap = is_overlap[keep]
    is_adjacent = is_adjacent[keep]
    is_disjoint = is_disjoint[keep]
    n_kept = int(src_idx.shape[0])

    angle = np.arctan2(-dr, dc)
    bucket_fwd = np.mod(np.rint(angle / (math.pi / 4)).astype(np.int16), 8)
    bucket_rev = np.mod(bucket_fwd + 4, 8)

    mutual = is_overlap & (overlap == ca) & (overlap == cb)
    a_contains_b = is_overlap & (~mutual) & (overlap == cb)  # source contains target
    b_contains_a = is_overlap & (~mutual) & (overlap == ca)  # target contains source
    partial = is_overlap & (~mutual) & (~a_contains_b) & (~b_contains_a)

    # Drop the half of an asymmetric contains pair that would otherwise
    # carry rel=0 (no canonical name in that direction); the reverse half
    # records the real ``contains`` relation. After this filter every
    # emitted edge has rel ∈ {1, 2, 3}.
    contains = RELATION_CODES["contains"]
    rel_ij = np.zeros(n_kept, dtype=np.int8)
    rel_ij[a_contains_b] = contains
    rel_ij[mutual] = contains
    rel_ij[partial] = RELATION_CODES["overlaps"]
    rel_ij[is_adjacent] = RELATION_CODES["adjacent"]

    rel_ji = np.zeros(n_kept, dtype=np.int8)
    rel_ji[b_contains_a] = contains
    rel_ji[mutual] = contains
    rel_ji[partial] = RELATION_CODES["overlaps"]
    rel_ji[is_adjacent] = RELATION_CODES["adjacent"]

    keep_ij = rel_ij != 0
    keep_ji = rel_ji != 0

    cent_dir_ij = np.where(
        a_contains_b | mutual, np.int8(-1), bucket_fwd.astype(np.int8)
    )
    cent_dir_ji = np.where(
        b_contains_a | mutual, np.int8(-1), bucket_rev.astype(np.int8)
    )

    avs_active = is_adjacent | is_disjoint
    avs_dir_ij = np.where(avs_active, bucket_fwd.astype(np.int8), np.int8(-1))
    avs_dir_ji = np.where(avs_active, bucket_rev.astype(np.int8), np.int8(-1))
    avs_conf = np.where(avs_active, np.float32(1.0), np.float32(np.nan))

    cent_dist_arr = np.round(cent_dist_m.astype(np.float32), 1)
    overlap_smaller = np.minimum(ca, cb).astype(np.float32)
    overlap_frac = np.where(
        partial & (overlap_smaller > 0),
        np.round(overlap.astype(np.float32) / np.maximum(overlap_smaller, 1e-9), 3),
        np.float32(np.nan),
    )
    avs_dist = np.where(is_disjoint, cent_dist_arr, np.float32(np.nan))

    fwd_src = src_idx.astype(np.int32)
    fwd_dst = dst_idx.astype(np.int32)
    if emit_reverse:
        return {
            "src": np.concatenate([fwd_src[keep_ij], fwd_dst[keep_ji]]),
            "dst": np.concatenate([fwd_dst[keep_ij], fwd_src[keep_ji]]),
            "relation": np.concatenate([rel_ij[keep_ij], rel_ji[keep_ji]]),
            "cent_dir": np.concatenate([cent_dir_ij[keep_ij], cent_dir_ji[keep_ji]]),
            "avs_dir": np.concatenate([avs_dir_ij[keep_ij], avs_dir_ji[keep_ji]]),
            "avs_conf": np.concatenate([avs_conf[keep_ij], avs_conf[keep_ji]]),
            "cent_dist_m": np.concatenate(
                [cent_dist_arr[keep_ij], cent_dist_arr[keep_ji]]
            ),
            "overlap_frac": np.concatenate(
                [overlap_frac[keep_ij], overlap_frac[keep_ji]]
            ),
            "avs_dist_m": np.concatenate([avs_dist[keep_ij], avs_dist[keep_ji]]),
        }
    return {
        "src": fwd_src[keep_ij],
        "dst": fwd_dst[keep_ij],
        "relation": rel_ij[keep_ij],
        "cent_dir": cent_dir_ij[keep_ij],
        "avs_dir": avs_dir_ij[keep_ij],
        "avs_conf": avs_conf[keep_ij],
        "cent_dist_m": cent_dist_arr[keep_ij],
        "overlap_frac": overlap_frac[keep_ij],
        "avs_dist_m": avs_dist[keep_ij],
    }


def concat_edge_columns(chunks: list[dict]) -> dict:
    """Concatenate multiple edge-column dicts produced by ``emit_edge_columns``."""
    keys = (
        "src",
        "dst",
        "relation",
        "cent_dir",
        "avs_dir",
        "avs_conf",
        "cent_dist_m",
        "overlap_frac",
        "avs_dist_m",
    )
    non_empty = [c for c in chunks if c["src"].size > 0]
    if not non_empty:
        return empty_edge_columns()
    out: dict = {}
    for k in keys:
        out[k] = np.concatenate([c[k] for c in non_empty])
    return out


# ---------------------------------------------------------------------------
# Sparse cell-list edge construction
# ---------------------------------------------------------------------------


def sparse_edges_for_rows(
    *,
    index: CellIndex,
    rows: np.ndarray,
    centroids: np.ndarray,
    cell_counts: np.ndarray,
    cell_size_m: float,
) -> dict:
    """Build edges for ``rows`` against the whole index, in row-id space.

    ``rows`` are indices into ``index`` whose edges need computing: the
    freshly appended rows on an upsert, or the rows whose footprint just
    changed on a replace. Every unordered pair touching ``rows`` is
    emitted exactly once, with its reverse, including pairs where both
    ends are in ``rows``. ``centroids`` and ``cell_counts`` are the full
    index-space arrays, so ``src`` / ``dst`` in the returned columns are
    already real row ids and need no remapping.

    Output is the edge set a dense pairwise mask intersection produces for
    the same footprints, with pairs grouped by the ``rows`` member that
    emitted them.
    """
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if rows.size == 0:
        return empty_edge_columns()

    src_all: list[np.ndarray] = []
    dst_all: list[np.ndarray] = []
    ov_all: list[np.ndarray] = []
    adj_all: list[np.ndarray] = []

    for pos in range(rows.size):
        a = int(rows[pos])
        cand, overlap, adjacency = index.score(index.cells(a))
        if cand.size == 0:
            continue
        # Keep touching pairs only, and drop both self and the members of
        # ``rows`` not yet processed: those pick the pair up on their own
        # turn, which is what holds each unordered pair to one emission.
        keep = (adjacency > 0) & ~np.isin(cand, rows[pos:])
        if not np.any(keep):
            continue
        cand = cand[keep]
        src_all.append(np.full(cand.size, a, dtype=np.int32))
        dst_all.append(cand.astype(np.int32))
        ov_all.append(overlap[keep])
        adj_all.append(adjacency[keep])

    if not src_all:
        return empty_edge_columns()

    src = np.concatenate(src_all)
    dst = np.concatenate(dst_all)
    dr = (centroids[dst, 0] - centroids[src, 0]).astype(np.float32)
    dc = (centroids[dst, 1] - centroids[src, 1]).astype(np.float32)
    return emit_edge_columns(
        src_idx=src,
        dst_idx=dst,
        overlap=np.concatenate(ov_all),
        dilated_hit=np.concatenate(adj_all),
        ca=cell_counts[src].astype(np.int64),
        cb=cell_counts[dst].astype(np.int64),
        dr=dr,
        dc=dc,
        cent_dist_m=(np.sqrt(dr * dr + dc * dc) * np.float32(cell_size_m)).astype(
            np.float32
        ),
        emit_reverse=True,
    )
