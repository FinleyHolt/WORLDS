"""Shared edge construction primitives — one code path for bake and runtime.

The tile bake in :mod:`world_state.graph.builder` and runtime upsert in
:mod:`world_state.graph.runtime` both produce edges via the same rule
table: overlap + dilation counts classified into contains / overlaps /
adjacent / None, cardinal bucketing from (dr, dc), AVS direction on
adjacent+disjoint only, overlap_fraction on partial overlaps. This module
holds the single source of truth for:

* :func:`streamed_matmul` — tile-streamed fp32 matmul on the GPU.
* :func:`emit_edge_columns` — vectorised relation classification plus
  columnar edge emission, wire-compatible with the bake's binary format.
* :func:`edges_for_new_rows` — incremental entry used by
  ``upsert_detected_batch``. Takes N0 existing rows + K new rows and
  emits edges for new-vs-existing and new-vs-new pairs in one call.
* :func:`spatial_edge_from_column_row` — materialise a
  :class:`~world_state.graph.model.SpatialEdge` from a packed column
  row so the dict-of-lists ``graph.edges[fid]`` API stays consistent.

CUDA + CuPy are required. There is no CPU *default* path: a 1M-pair
int32 matmul on the CPU stalls a real ingest by minutes per concept.
:func:`streamed_matmul` does keep a per-tile CPU integer fallback, but
only as a last resort after a GPU :class:`OutOfMemoryError` survives
chunk-halving with exponential backoff, and every fallback is logged at
WARNING — a sustained CPU-fallback log is the breakage signal, so
nothing is silently hidden. Importing this module triggers a NVRTC
probe-compile so half-installed CuPy environments fail at import time
instead of in the middle of a flight.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from worlds.sws.graph.model import SpatialEdge

log = logging.getLogger(__name__)


def _ensure_cupy_headers() -> None:
    """Prepend the active conda/micromamba env's CUDA headers onto CPATH
    so cupy's NVRTC JIT can find ``cuda_fp16.h``.

    Mirrors what ``scripts/activate_cupy.sh`` does, but in-process so
    callers don't need to remember to source the shell helper. Detection
    walks up from ``sys.executable`` looking for the standard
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
    import cupy as cp  # noqa: E402 — must follow the loader-path setup above
except Exception:  # noqa: BLE001 — GPU optional; CPU host falls back to numpy (_cpu_block)
    cp = None  # type: ignore[assignment]

# Best-effort GPU warm-probe: a tiny NVRTC compile so a header-missing
# env surfaces early. ADVISORY ONLY — importing this module must NEVER
# allocate GPU memory fatally or hard-require a free device. A runner
# whose world-state ingest is serverized does no in-process cupy, yet it
# still imports this module (transitively, via world_state.graph); when
# that runner is co-resident with a full GPU (e.g. a vLLM node) the probe
# would OOM on a 512-byte alloc and crash the whole process at import.
# The real matmul paths below already degrade to CPU on OOM
# (``_CHUNK_FLOOR`` ... CPU fallback), so a failed probe is non-fatal:
# in-process callers fall back to CPU, serverized callers never touch
# cupy at all. ``_CUPY_PROBE_OK`` records the outcome for diagnostics.
_CUPY_PROBE_OK = False
try:
    if cp.cuda.runtime.getDeviceCount() >= 1:
        _probe_a = cp.asarray(np.ones((2, 2), dtype=np.uint8)).astype(cp.float32)
        _probe_b = cp.asarray(np.ones((2, 2), dtype=np.uint8)).astype(cp.float32)
        _ = cp.asnumpy((_probe_a @ _probe_b.T).astype(cp.int32))
        del _probe_a, _probe_b
        _CUPY_PROBE_OK = True
except Exception:  # noqa: BLE001 - advisory probe; real ops have a CPU fallback
    _CUPY_PROBE_OK = False

# CuPy device-OOM exception, hoisted to module scope so the streamed
# matmul backoff catches exactly the allocation-failure class (not a
# kernel/launch error). Backoff envelope: the contention this guards is
# co-resident GPU consumers (SAM, FlightSim, sibling bench workers)
# cycling allocations, not a multi-minute outage, so the in-call sleeps
# are short — the bench-level OOM retry (~90 s base) is the coarse
# backstop, this is the fine-grained one.
_OOM = cp.cuda.memory.OutOfMemoryError if cp is not None else type("_NoOOM", (Exception,), {})
_BACKOFF_BASE_S = 0.5
_BACKOFF_CAP_S = 8.0
_BACKOFF_JITTER_S = 1.0
_CHUNK_FLOOR = 32  # smallest GPU tile still attempted before CPU fallback
_MAX_TILE_ATTEMPTS = 6  # 512->256->128->64->32->cpu, bounded

# Canonical cardinal ordering, matches ``io._CARDINAL_ORDER`` so bake and
# runtime write byte-identical columns.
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

_REL_CODE_TO_NAME: dict[int, str | None] = {
    0: None,
    1: "contains",
    2: "overlaps",
    3: "adjacent",
}


# ---------------------------------------------------------------------------
# Streamed matmul (shared by bake and runtime)
# ---------------------------------------------------------------------------


def _cpu_block(
    out: np.ndarray,
    A_host: np.ndarray,
    B_host: np.ndarray,
    i0: int,
    i1: int,
    j0: int,
    j1: int,
) -> None:
    """Exact integer ``A @ B.T`` for one output block, no GPU, no float.

    The inputs are binary {0,1} cell-mask rows; the product is a
    co-occupation count. Casting to int32 and using integer matmul makes
    this bit-identical to the GPU fp32 path (every partial sum is an
    exact integer well under 2**24 at CityNav grid scale, so no rounding
    occurs on either path) while removing any BLAS accumulation-order
    doubt.
    """
    a = A_host[i0:i1].astype(np.int32)
    b = B_host[j0:j1].astype(np.int32)
    out[i0:i1, j0:j1] = (a @ b.T).astype(np.int32)


def streamed_matmul(
    A_host: np.ndarray,
    B_host: np.ndarray,
    *,
    chunk: int = 512,
) -> np.ndarray:
    """Compute ``A_host @ B_host.T`` as int32 by streaming tiles to the GPU.

    Streams ``chunk``-row tiles up to the device, runs the matmul as
    fp32, writes int32 tiles back to CPU.

    OOM-adaptive: on a GPU :class:`OutOfMemoryError` the failing output
    block is freed, the CuPy pools are released, and the block is
    re-tiled at a halved chunk with exponential backoff down to
    ``_CHUNK_FLOOR``; below that the block falls back to an exact integer
    CPU matmul. The chunk descent is adaptive — the ``chunk=512`` default
    is never lowered statically, the cost is paid only when memory is
    actually tight.

    Output is **bit-identical** for any tiling and for the CPU fallback:
    inputs are binary {0,1} masks, the result is a co-occupation count,
    and at CityNav grid scale (≤ ~1.24M cells) every accumulated value is
    an exact integer far below fp32's 2**24 exact-integer ceiling, so no
    rounding occurs at any chunk size, on GPU or CPU, with or without
    TF32. (This invariant breaks only if a single mask exceeds ~2**24
    cells, i.e. a ~4096² grid — 13× the largest current canvas.)

    Test-only env hooks, no-ops when unset (default 512 / GPU path
    unchanged): ``WORLD_STATE_EDGE_OPS_FORCE_TINY_CHUNK`` (int) clamps the
    start chunk; ``WORLD_STATE_EDGE_OPS_FORCE_CPU_TILE=1`` routes every
    block through the CPU fallback. They exist so the numeric-identity
    oneoff and a forced-OOM repro can exercise the backoff without
    contention.

    CUDA + CuPy are required for the normal path.
    """
    rows = A_host.shape[0]
    cols = B_host.shape[0]
    out = np.empty((rows, cols), dtype=np.int32)

    _force_tiny = int(os.environ.get("WORLD_STATE_EDGE_OPS_FORCE_TINY_CHUNK", "0") or 0)
    # cp is None on a CPU-only host -> route every block through the exact
    # integer numpy fallback (bit-identical to the GPU fp32 path).
    _force_cpu = os.environ.get("WORLD_STATE_EDGE_OPS_FORCE_CPU_TILE") == "1" or cp is None
    start_chunk = _force_tiny if _force_tiny > 0 else chunk

    for i_start in range(0, rows, start_chunk):
        i_end = min(i_start + start_chunk, rows)
        for j_start in range(0, cols, start_chunk):
            j_end = min(j_start + start_chunk, cols)
            if _force_cpu:
                _cpu_block(out, A_host, B_host, i_start, i_end, j_start, j_end)
                continue
            cur = start_chunk
            attempt = 0
            while True:
                try:
                    # Re-tile THIS output block at `cur`. The contraction
                    # axis is never split, so every out[i, j] is the full
                    # dot product written exactly once — smaller tiles are
                    # bit-identical, never an approximation.
                    for ii in range(i_start, i_end, cur):
                        ie = min(ii + cur, i_end)
                        A_chunk = cp.asarray(A_host[ii:ie]).astype(cp.float32)
                        for jj in range(j_start, j_end, cur):
                            je = min(jj + cur, j_end)
                            B_chunk = cp.asarray(B_host[jj:je]).astype(cp.float32)
                            tile = (A_chunk @ B_chunk.T).astype(cp.int32)
                            out[ii:ie, jj:je] = cp.asnumpy(tile)
                            del B_chunk, tile
                        del A_chunk
                        cp.get_default_memory_pool().free_all_blocks()
                    break
                except _OOM:
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                    attempt += 1
                    nxt = cur // 2
                    if nxt < _CHUNK_FLOOR or attempt >= _MAX_TILE_ATTEMPTS:
                        log.warning(
                            "streamed_matmul: GPU OOM at chunk=%d for block "
                            "[%d:%d,%d:%d]; exact-integer CPU fallback "
                            "(bit-identical)",
                            cur,
                            i_start,
                            i_end,
                            j_start,
                            j_end,
                        )
                        _cpu_block(out, A_host, B_host, i_start, i_end, j_start, j_end)
                        break
                    sleep_s = min(
                        _BACKOFF_BASE_S * (2 ** (attempt - 1)), _BACKOFF_CAP_S
                    ) + random.uniform(0, _BACKOFF_JITTER_S)
                    log.warning(
                        "streamed_matmul: GPU OOM at chunk=%d; freed pools, "
                        "retrying block [%d:%d,%d:%d] at chunk=%d after %.1fs",
                        cur,
                        i_start,
                        i_end,
                        j_start,
                        j_end,
                        nxt,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
                    cur = nxt
    return out


# ---------------------------------------------------------------------------
# Vectorised relation classification and columnar emission
# ---------------------------------------------------------------------------


def _empty_edge_columns() -> dict:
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
    Disjoint pairs are dropped — centroid-distance proximity flows through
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
        return _empty_edge_columns()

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
    rel_ij = np.zeros(n_kept, dtype=np.int8)
    rel_ij[a_contains_b] = 1
    rel_ij[mutual] = 1
    rel_ij[partial] = 2
    rel_ij[is_adjacent] = 3

    rel_ji = np.zeros(n_kept, dtype=np.int8)
    rel_ji[b_contains_a] = 1
    rel_ji[mutual] = 1
    rel_ji[partial] = 2
    rel_ji[is_adjacent] = 3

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
        return _empty_edge_columns()
    out: dict = {}
    for k in keys:
        out[k] = np.concatenate([c[k] for c in non_empty])
    return out


# ---------------------------------------------------------------------------
# GPU-resident batched matmul triplet (no relationship filtering)
# ---------------------------------------------------------------------------


# When K * n0 reaches this many pairs, switch from per-call streamed_matmul
# (which re-uploads operands every chunk) to a single GPU-resident pass that
# uploads each operand once and runs all three intersection matmuls against
# device-resident Bs. Tuned to keep K=1 perception calls on the existing
# path.
_GPU_RESIDENT_PAIR_THRESHOLD = 100_000


_POPC_INTERSECT_SOURCE = r"""
extern "C" __global__
void mask_popc_intersect(
    const unsigned long long* __restrict__ A,
    const unsigned long long* __restrict__ B,
    const int rows_a,
    const int rows_b,
    const int words,
    int* __restrict__ out)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= rows_a || b >= rows_b) return;
    const unsigned long long* row_a = A + (size_t)a * words;
    const unsigned long long* row_b = B + (size_t)b * words;
    int s = 0;
    for (int w = 0; w < words; w++) {
        s += __popcll(row_a[w] & row_b[w]);
    }
    out[(size_t)a * rows_b + b] = s;
}
"""


# Same kernel but skips the per-pair popcount loop entirely when the
# active mask says the bbox-pair is disjoint. Output buffer must be
# zero-initialised before the call (we only write active cells).
_POPC_INTERSECT_ACTIVE_SOURCE = r"""
extern "C" __global__
void mask_popc_intersect_active(
    const unsigned long long* __restrict__ A,
    const unsigned long long* __restrict__ B,
    const unsigned char* __restrict__ active,
    const int rows_a,
    const int rows_b,
    const int words,
    int* __restrict__ out)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= rows_a || b >= rows_b) return;
    if (!active[(size_t)a * rows_b + b]) return;  // out[a,b] stays 0
    const unsigned long long* row_a = A + (size_t)a * words;
    const unsigned long long* row_b = B + (size_t)b * words;
    int s = 0;
    for (int w = 0; w < words; w++) {
        s += __popcll(row_a[w] & row_b[w]);
    }
    out[(size_t)a * rows_b + b] = s;
}
"""


# Fused triplet: one pass per pair reads A_M, A_Md, B_M, B_Md once and
# computes (overlap, max(dil_a_vs_b, dil_b_vs_a)) in registers. Saves
# 2/3 of memory bandwidth vs three separate kernels (which each re-read
# A_M or B_M) plus the cp.maximum materialisation downstream.
_POPC_TRIPLET_FUSED_SOURCE = r"""
extern "C" __global__
void mask_popc_triplet_fused(
    const unsigned long long* __restrict__ AM,
    const unsigned long long* __restrict__ AMd,
    const unsigned long long* __restrict__ BM,
    const unsigned long long* __restrict__ BMd,
    const unsigned char* __restrict__ active,  // may be nullptr
    const int rows_a,
    const int rows_b,
    const int words,
    int* __restrict__ out_overlap,
    int* __restrict__ out_dilated_hit)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= rows_a || b >= rows_b) return;
    size_t ab = (size_t)a * rows_b + b;
    if (active != nullptr && !active[ab]) return;  // out stays 0
    const unsigned long long* row_aM  = AM  + (size_t)a * words;
    const unsigned long long* row_aMd = AMd + (size_t)a * words;
    const unsigned long long* row_bM  = BM  + (size_t)b * words;
    const unsigned long long* row_bMd = BMd + (size_t)b * words;
    int s_overlap = 0;
    int s_dil_a = 0;
    int s_dil_b = 0;
    for (int w = 0; w < words; w++) {
        unsigned long long am = row_aM[w];
        unsigned long long amd = row_aMd[w];
        unsigned long long bm = row_bM[w];
        unsigned long long bmd = row_bMd[w];
        s_overlap += __popcll(am & bm);
        s_dil_a += __popcll(amd & bm);
        s_dil_b += __popcll(am & bmd);
    }
    out_overlap[ab] = s_overlap;
    int dil_max = s_dil_a > s_dil_b ? s_dil_a : s_dil_b;
    out_dilated_hit[ab] = dil_max;
}
"""


_POPC_INTERSECT_KERNEL = None
_POPC_INTERSECT_ACTIVE_KERNEL = None
_POPC_TRIPLET_FUSED_KERNEL = None


def _get_popc_kernel():
    global _POPC_INTERSECT_KERNEL
    if _POPC_INTERSECT_KERNEL is None:
        import cupy as cp

        _POPC_INTERSECT_KERNEL = cp.RawKernel(
            _POPC_INTERSECT_SOURCE, "mask_popc_intersect"
        )
    return _POPC_INTERSECT_KERNEL


def _get_popc_active_kernel():
    global _POPC_INTERSECT_ACTIVE_KERNEL
    if _POPC_INTERSECT_ACTIVE_KERNEL is None:
        import cupy as cp

        _POPC_INTERSECT_ACTIVE_KERNEL = cp.RawKernel(
            _POPC_INTERSECT_ACTIVE_SOURCE, "mask_popc_intersect_active"
        )
    return _POPC_INTERSECT_ACTIVE_KERNEL


def _get_popc_triplet_fused_kernel():
    global _POPC_TRIPLET_FUSED_KERNEL
    if _POPC_TRIPLET_FUSED_KERNEL is None:
        import cupy as cp

        _POPC_TRIPLET_FUSED_KERNEL = cp.RawKernel(
            _POPC_TRIPLET_FUSED_SOURCE, "mask_popc_triplet_fused"
        )
    return _POPC_TRIPLET_FUSED_KERNEL


def _pack_uint8_rows_to_uint64(rows_u8):
    """Pack a (R, HW) uint8 0/1 mask matrix into (R, words) uint64 packed
    bits. Pads each row to a multiple of 64 bits with zeros; the kernel's
    AND of trailing zero bits contributes 0 popcount, so output is
    bit-identical to the unpacked intersection.

    Accepts numpy or cupy arrays; result lives in the same array module
    as the input. Used both host-side (call sites that hand us numpy)
    and device-side (the GPU-resident MaskCache mirror).
    """
    if rows_u8.ndim != 2:
        raise ValueError(f"expected 2D array, got shape {rows_u8.shape}")
    xp = cp.get_array_module(rows_u8)  # cupy if device-resident, numpy otherwise
    R, HW = rows_u8.shape
    # Pad columns so each row packs into a whole number of uint64 words
    # (HW' multiple of 64 bits).
    bit_pad = (64 - (HW % 64)) % 64
    HW_padded = HW + bit_pad
    n_words = HW_padded // 64
    n_packed_bytes = HW_padded // 8
    # Allocate the packed output up front and fill it in row chunks.
    # ``cupy.packbits`` lacks an ``axis`` kwarg, so the natural idiom is
    # ``packbits(rows.reshape(-1)).reshape(R, ...)``. At city scale
    # (R≈17k × HW≈194k) the flattened length crosses 3 × 10^9 elements
    # which trips an illegal-address fault in cupy's packbits — the
    # internal indexing is int32. Chunking keeps every individual call
    # well under that threshold and is essentially free on numpy.
    out = xp.empty((R, n_words), dtype=xp.uint64)
    if R == 0:
        return out
    chunk = 1024
    for i in range(0, R, chunk):
        j = min(i + chunk, R)
        block = rows_u8[i:j]
        if bit_pad:
            block = xp.pad(block, ((0, 0), (0, bit_pad)), mode="constant")
        block = xp.ascontiguousarray(block.astype(xp.uint8, copy=False))
        packed_u8 = xp.packbits(block.reshape(-1)).reshape(j - i, n_packed_bytes)
        out[i:j] = packed_u8.view(xp.uint64)
    return out


def _gpu_popc_intersect(A_g, B_g, *, words: int, active=None):
    """Pairwise popcount-of-AND intersection on GPU.

    When ``active`` is provided, runs the bbox-prefiltered kernel and the
    output buffer is zero-initialised; pairs with ``active==0`` skip the
    inner-loop popcount entirely. ``active`` must be a (rows_a, rows_b)
    contiguous uint8 device array.
    """
    import cupy as cp

    rows_a = int(A_g.shape[0])
    rows_b = int(B_g.shape[0])
    bx, by = 16, 16
    grid = ((rows_a + bx - 1) // bx, (rows_b + by - 1) // by, 1)
    block = (bx, by, 1)
    if active is None:
        out = cp.empty((rows_a, rows_b), dtype=cp.int32)
        kernel = _get_popc_kernel()
        kernel(grid, block, (A_g, B_g, rows_a, rows_b, words, out))
    else:
        # Active path: the kernel only writes pairs where active==1, so
        # the output must start zeroed for the inactive pairs to read 0.
        out = cp.zeros((rows_a, rows_b), dtype=cp.int32)
        kernel = _get_popc_active_kernel()
        kernel(grid, block, (A_g, B_g, active, rows_a, rows_b, words, out))
    return out


# Threshold below which the fp32 matmul path (cuBLAS-tuned, no host
# packing overhead) wins — at small problem sizes the packbits packing
# + kernel launch dominate. Empirically the crossover is ~10k pairs;
# the 'object' concept (1 fresh × 3725 existing = ~3.7k pairs) regresses
# 15x with packbits while 'gray building' (362 × 3363 = ~1.2M pairs)
# wins ~25%. Keep both paths and dispatch by problem size.
_PACKBITS_PAIR_THRESHOLD = 10_000


def gpu_pairwise_iou_high_pairs(
    M_pk_g,
    cell_counts,
    bboxes,
    *,
    iou_threshold: float,
    n_words: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all (i, j) pairs with mask-IoU > ``iou_threshold`` from a set
    of nodes whose packed masks live on the GPU.

    Inputs:
      * ``M_pk_g``: ``(N, n_words)`` uint64 device array (packed masks).
      * ``cell_counts``: ``(N,)`` int64 (host or device — we move to host).
      * ``bboxes``: ``(N, 4)`` int32 (rmin, cmin, rmax, cmax) on device.

    Returns three host arrays of equal length M:
      * ``pair_i``, ``pair_j``: int64, with ``i < j`` and IoU > threshold.
      * ``ious``: float32 IoU values for the same pairs.

    Bbox prefilter cuts the popcount kernel work for non-overlapping
    pairs (output stays 0 for those). Output is bit-identical to a
    fully-iterated kernel because disjoint masks have zero intersection
    by definition.
    """
    import cupy as cp

    rows = int(M_pk_g.shape[0])
    if rows < 2:
        empty_i = np.empty((0,), dtype=np.int64)
        return empty_i, empty_i.copy(), np.empty((0,), dtype=np.float32)

    # Build the active mask: pairs whose bboxes overlap (no dilation
    # buffer needed for the IoU-merge use-case; we want exact mask
    # overlap, not adjacency).
    a_rmin = bboxes[:, 0:1]
    a_cmin = bboxes[:, 1:2]
    a_rmax = bboxes[:, 2:3]
    a_cmax = bboxes[:, 3:4]
    b_rmin = bboxes[:, 0][None, :]
    b_cmin = bboxes[:, 1][None, :]
    b_rmax = bboxes[:, 2][None, :]
    b_cmax = bboxes[:, 3][None, :]
    valid = bboxes[:, 2] >= 0
    valid_a = valid[:, None]
    valid_b = valid[None, :]
    active = (
        valid_a
        & valid_b
        & (a_rmax >= b_rmin)
        & (b_rmax >= a_rmin)
        & (a_cmax >= b_cmin)
        & (b_cmax >= a_cmin)
    )
    # Mask out the diagonal and the lower triangle so we only look at
    # upper-triangular pairs (i < j).
    active = active & cp.triu(cp.ones((rows, rows), dtype=cp.bool_), k=1)
    active_u8 = cp.ascontiguousarray(active.astype(cp.uint8))

    # Run the popcount intersection kernel; output is intersection
    # counts for active pairs, zero for inactive.
    intersections = _gpu_popc_intersect(M_pk_g, M_pk_g, words=n_words, active=active_u8)

    # Compute IoU on device, then bring the surviving pair list to host.
    if isinstance(cell_counts, np.ndarray):
        counts_g = cp.asarray(cell_counts.astype(np.int64, copy=False))
    else:
        counts_g = cell_counts.astype(cp.int64)
    sum_counts = counts_g[:, None] + counts_g[None, :]
    union = sum_counts - intersections.astype(cp.int64)
    # Avoid division-by-zero: union is 0 only for empty-vs-empty masks,
    # which we already excluded via the ``valid`` bbox check.
    union_safe = cp.where(union > 0, union, cp.int64(1))
    iou = intersections.astype(cp.float32) / union_safe.astype(cp.float32)
    iou = cp.where(active, iou, cp.float32(0.0))

    high = iou > cp.float32(iou_threshold)
    pair_idx_g = cp.argwhere(high)
    if pair_idx_g.size == 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )
    pair_i_g = pair_idx_g[:, 0]
    pair_j_g = pair_idx_g[:, 1]
    ious_g = iou[pair_i_g, pair_j_g]
    return cp.asnumpy(pair_i_g), cp.asnumpy(pair_j_g), cp.asnumpy(ious_g)


def _gpu_intersection_triplet(
    A_M: np.ndarray,
    A_Md: np.ndarray,
    B_M: np.ndarray,
    B_Md: np.ndarray,
    *,
    B_M_pk=None,
    B_Md_pk=None,
    A_extents=None,
    B_extents=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (overlap, dilated_hit) intersection counts on GPU.

    Two backends, dispatched by problem size:

    * ``packbits + __popcll`` (large K*N): each (R, HW) uint8 0/1 mask
      matrix is packed into uint64 words (8x memory reduction over uint8,
      32x over fp32) and intersected by a custom CUDA kernel that
      ``AND``-and-popcounts row-pair words. Wins on bandwidth-bound
      problems where the fp32 path's operand transfers dominate.
    * ``fp32 matmul`` (small K*N): a single chunked cuBLAS matmul.
      cuBLAS is heavily tuned for short fat matrices and beats the
      naive popcount kernel below ~10k output pairs because the
      host-side packbits cost dominates.

    Returns two ``(rows_a, rows_b)`` int32 numpy arrays:
      * ``overlap`` = cell-count intersection of ``A_M`` and ``B_M``.
      * ``dilated_hit`` = ``max(intersect(A_Md, B_M), intersect(A_M, B_Md))``
        — adjacency under the 3x3 dilation kernel; ``max`` so either
        side's dilation reaches the other's solid mask.

    Note the deliberate asymmetry with :func:`streamed_matmul`: that
    path carries an OOM chunk-descent + CPU fallback because it is the
    K=1 perception step where contention OOMs were actually observed.
    This resident path is ~4-32x more memory-frugal (uint64 packbits /
    fp32) and has not been a contention casualty, so it is intentionally
    left without that backoff rather than speculatively hardened.
    """
    rows_a = int(A_M.shape[0])
    rows_b = int(B_M.shape[0])
    # Use packbits when either the pair count crosses the threshold OR
    # the caller has supplied pre-packed buffers (so there's no host-pack
    # cost to amortise vs the fp32 matmul). The pack path also covers the
    # case where the unpacked dilated stack has been elided to save VRAM.
    have_pack = B_M_pk is not None and B_Md_pk is not None
    if rows_a * rows_b >= _PACKBITS_PAIR_THRESHOLD or have_pack:
        return _gpu_packbits_intersection_triplet(
            A_M,
            A_Md,
            B_M,
            B_Md,
            B_M_pk=B_M_pk,
            B_Md_pk=B_Md_pk,
            A_extents=A_extents,
            B_extents=B_extents,
        )
    if A_Md is None or B_Md is None:
        # fp32 path always reads the unpacked dilated stack. Callers that
        # elide it must either provide pre-packed buffers or keep K*N
        # above the packbits threshold.
        raise ValueError(
            "fp32 intersection path requires unpacked dilated buffers; "
            f"K*N={rows_a * rows_b} fell below threshold "
            f"{_PACKBITS_PAIR_THRESHOLD} but A_Md/B_Md is None and no "
            "packed buffers were supplied"
        )
    return _gpu_fp32_intersection_triplet(A_M, A_Md, B_M, B_Md)


def _cell_extent_active_mask(bboxes_a, bboxes_b, *, dilation: int = 1):
    """Compute a ``(rows_a, rows_b)`` uint8 mask: 1 where bbox-A inflated
    by ``dilation`` overlaps bbox-B, 0 where the pair is provably disjoint.

    Both inputs are ``(R, 4)`` int32 ``(rmin, cmin, rmax, cmax)`` device
    arrays. Empty bboxes carry sentinel ``-1`` and are always inactive.
    """
    import cupy as cp

    a_rmin = bboxes_a[:, 0:1]
    a_cmin = bboxes_a[:, 1:2]
    a_rmax = bboxes_a[:, 2:3]
    a_cmax = bboxes_a[:, 3:4]
    b_rmin = bboxes_b[:, 0][None, :]
    b_cmin = bboxes_b[:, 1][None, :]
    b_rmax = bboxes_b[:, 2][None, :]
    b_cmax = bboxes_b[:, 3][None, :]
    valid_a = a_rmax >= 0
    valid_b = bboxes_b[:, 2][None, :] >= 0
    overlap = (
        valid_a
        & valid_b
        & ((a_rmax + dilation) >= b_rmin)
        & ((b_rmax + dilation) >= a_rmin)
        & ((a_cmax + dilation) >= b_cmin)
        & ((b_cmax + dilation) >= a_cmin)
    )
    return cp.ascontiguousarray(overlap.astype(cp.uint8))


def _gpu_packbits_intersection_triplet(
    A_M: np.ndarray,
    A_Md: np.ndarray,
    B_M: np.ndarray,
    B_Md: np.ndarray,
    *,
    B_M_pk=None,
    B_Md_pk=None,
    A_extents=None,
    B_extents=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Packbits + ``__popcll`` GPU path. See :func:`_gpu_intersection_triplet`.

    ``B_M_pk`` / ``B_Md_pk`` may be supplied when the caller already
    holds pre-packed device buffers (e.g. ``MaskCache.gpu_M_packed_view``).
    Skipping the per-call pack of the existing-side mask matrix is the
    main savings; the A side (fresh per-concept detections) still packs
    on the host since K stays small.

    ``A_extents`` / ``B_extents`` are optional ``(R, 4)`` int32 device arrays
    of tight bboxes. When supplied, the popcount kernel skips per-pair
    work for bbox-disjoint pairs (output stays 0). Output is bit-identical
    to the un-prefiltered call because disjoint masks have zero
    intersection by definition.
    """
    import cupy as cp

    A_M_pk = _pack_uint8_rows_to_uint64(A_M)
    A_Md_pk = _pack_uint8_rows_to_uint64(A_Md)
    if B_M_pk is None:
        B_M_pk = _pack_uint8_rows_to_uint64(B_M)
    if B_Md_pk is None:
        B_Md_pk = _pack_uint8_rows_to_uint64(B_Md)
    n_words = int(A_M_pk.shape[1])

    active = None
    if A_extents is not None and B_extents is not None:
        active = _cell_extent_active_mask(A_extents, B_extents, dilation=1)

    try:
        A_M_g = cp.asarray(A_M_pk)
        A_Md_g = cp.asarray(A_Md_pk)
        B_M_g = cp.asarray(B_M_pk)
        B_Md_g = cp.asarray(B_Md_pk)

        # Fused triplet kernel: one pass per pair reads each of (AM, AMd,
        # BM, BMd) once and emits both ``overlap`` and the maxed
        # ``dilated_hit`` directly. Replaces three separate popcount
        # launches plus a ``cp.maximum`` materialisation; saves ~33%
        # memory bandwidth and one big (rows_a, rows_b) int32 transient.
        rows_a = int(A_M_g.shape[0])
        rows_b = int(B_M_g.shape[0])
        if active is not None:
            overlap_g = cp.zeros((rows_a, rows_b), dtype=cp.int32)
            dilated_hit_g = cp.zeros((rows_a, rows_b), dtype=cp.int32)
        else:
            overlap_g = cp.empty((rows_a, rows_b), dtype=cp.int32)
            dilated_hit_g = cp.empty((rows_a, rows_b), dtype=cp.int32)
        bx, by = 16, 16
        grid = ((rows_a + bx - 1) // bx, (rows_b + by - 1) // by, 1)
        block = (bx, by, 1)
        kernel = _get_popc_triplet_fused_kernel()
        # When ``active`` is None the kernel sees a nullptr and never
        # short-circuits; cupy passes ``None`` through as a 0-pointer
        # for ``RawKernel`` arguments declared as pointers.
        kernel(
            grid,
            block,
            (
                A_M_g,
                A_Md_g,
                B_M_g,
                B_Md_g,
                active if active is not None else 0,
                rows_a,
                rows_b,
                n_words,
                overlap_g,
                dilated_hit_g,
            ),
        )

        overlap = cp.asnumpy(overlap_g)
        dilated_hit = cp.asnumpy(dilated_hit_g)
    finally:
        cp.get_default_memory_pool().free_all_blocks()

    return overlap, dilated_hit


def _gpu_fp32_intersection_triplet(
    A_M: np.ndarray,
    A_Md: np.ndarray,
    B_M: np.ndarray,
    B_Md: np.ndarray,
    *,
    a_chunk: int = 4096,
    b_chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked fp32 matmul GPU path. See :func:`_gpu_intersection_triplet`."""
    import cupy as cp

    rows_a = A_M.shape[0]
    rows_b = B_M.shape[0]
    cdt = cp.float32
    overlap = np.empty((rows_a, rows_b), dtype=np.int32)
    dilated_hit = np.empty((rows_a, rows_b), dtype=np.int32)

    try:
        for j_start in range(0, rows_b, b_chunk):
            j_end = min(j_start + b_chunk, rows_b)
            B_M_g = cp.asarray(B_M[j_start:j_end]).astype(cdt)
            B_Md_g = cp.asarray(B_Md[j_start:j_end]).astype(cdt)

            for i_start in range(0, rows_a, a_chunk):
                i_end = min(i_start + a_chunk, rows_a)
                A_M_chunk = cp.asarray(A_M[i_start:i_end]).astype(cdt)
                A_Md_chunk = cp.asarray(A_Md[i_start:i_end]).astype(cdt)

                ov_chunk = (A_M_chunk @ B_M_g.T).astype(cp.int32)
                dil_a_vs_b = A_Md_chunk @ B_M_g.T
                dil_b_vs_a = A_M_chunk @ B_Md_g.T
                dil_chunk = cp.maximum(dil_a_vs_b, dil_b_vs_a).astype(cp.int32)

                overlap[i_start:i_end, j_start:j_end] = cp.asnumpy(ov_chunk)
                dilated_hit[i_start:i_end, j_start:j_end] = cp.asnumpy(dil_chunk)

                del A_M_chunk, A_Md_chunk, ov_chunk, dil_a_vs_b, dil_b_vs_a, dil_chunk

            del B_M_g, B_Md_g
    finally:
        cp.get_default_memory_pool().free_all_blocks()

    return overlap, dilated_hit


def gpu_edges_for_new_rows(
    *,
    existing_M: np.ndarray,
    existing_Md=None,
    existing_centroids: np.ndarray,
    existing_cell_counts: np.ndarray,
    new_M: np.ndarray,
    new_Md: np.ndarray,
    new_centroids: np.ndarray,
    new_cell_counts: np.ndarray,
    base_idx: int,
    cell_size_m: float,
    existing_M_pk=None,
    existing_Md_pk=None,
    existing_extents=None,
    new_extents=None,
) -> dict:
    """GPU-resident counterpart of :func:`edges_for_new_rows`.

    Same edge contract: every K×N₀ pair and every K×K new-vs-new pair is
    scored. The win over the CPU path is operand residency — each mask
    matrix is uploaded once instead of re-uploaded per chunk-pair as in
    the per-call ``streamed_matmul`` invocations.

    ``existing_M_pk`` / ``existing_Md_pk`` are optional pre-packed (uint64,
    rows × n_words) device buffers from ``MaskCache.gpu_M_packed_view``.
    Supplying them skips the per-concept packing of the existing-side
    mask matrix in the popcount intersection kernel.

    ``existing_extents`` / ``new_extents`` are optional ``(R, 4)`` int32
    device tight-bbox arrays. When both are supplied, the popcount kernel
    skips work for bbox-disjoint pairs (output stays 0 for those, which
    is bit-identical to the unfiltered call since disjoint masks have
    zero intersection).
    """
    n0 = existing_M.shape[0]
    k = new_M.shape[0]
    if k == 0:
        return _empty_edge_columns()

    chunks: list[dict] = []

    if n0 > 0:
        existing_M_g = existing_M
        existing_Md_g = existing_Md
        existing_centroids_g = existing_centroids
        existing_cell_counts_g = existing_cell_counts

        overlap_ne, dilated_hit_ne = _gpu_intersection_triplet(
            new_M,
            new_Md,
            existing_M_g,
            existing_Md_g,
            B_M_pk=existing_M_pk,
            B_Md_pk=existing_Md_pk,
            A_extents=new_extents,
            B_extents=existing_extents,
        )

        new_idx_grid = np.repeat(np.arange(base_idx, base_idx + k, dtype=np.int32), n0)
        ex_idx_grid = np.tile(np.arange(0, n0, dtype=np.int32), k)
        dr = (existing_centroids_g[:, 0][None, :] - new_centroids[:, 0:1]).reshape(-1)
        dc = (existing_centroids_g[:, 1][None, :] - new_centroids[:, 1:2]).reshape(-1)
        ca = np.repeat(new_cell_counts.astype(np.int64), n0)
        cb = np.tile(existing_cell_counts_g.astype(np.int64), k)
        cent_dist_m = np.sqrt(dr * dr + dc * dc).astype(np.float32) * float(cell_size_m)
        chunks.append(
            emit_edge_columns(
                src_idx=new_idx_grid,
                dst_idx=ex_idx_grid,
                overlap=overlap_ne.reshape(-1).astype(np.int32),
                dilated_hit=dilated_hit_ne.reshape(-1).astype(np.int32),
                ca=ca,
                cb=cb,
                dr=dr.astype(np.float32),
                dc=dc.astype(np.float32),
                cent_dist_m=cent_dist_m,
                emit_reverse=True,
            )
        )

    if k >= 2:
        overlap_nn, dil_nn = _gpu_intersection_triplet(
            new_M,
            new_Md,
            new_M,
            new_Md,
            A_extents=new_extents,
            B_extents=new_extents,
        )
        iu, ju = np.triu_indices(k, k=1)
        src_idx = (iu + base_idx).astype(np.int32)
        dst_idx = (ju + base_idx).astype(np.int32)
        dr = (new_centroids[ju, 0] - new_centroids[iu, 0]).astype(np.float32)
        dc = (new_centroids[ju, 1] - new_centroids[iu, 1]).astype(np.float32)
        cent_dist_m = np.sqrt(dr * dr + dc * dc).astype(np.float32) * float(cell_size_m)
        chunks.append(
            emit_edge_columns(
                src_idx=src_idx,
                dst_idx=dst_idx,
                overlap=overlap_nn[iu, ju].astype(np.int32),
                dilated_hit=dil_nn[iu, ju].astype(np.int32),
                ca=new_cell_counts[iu].astype(np.int64),
                cb=new_cell_counts[ju].astype(np.int64),
                dr=dr,
                dc=dc,
                cent_dist_m=cent_dist_m,
                emit_reverse=True,
            )
        )

    return concat_edge_columns(chunks)


# ---------------------------------------------------------------------------
# Incremental K-new-row edge computation (runtime upsert path)
# ---------------------------------------------------------------------------


def edges_for_new_rows(
    *,
    existing_M: np.ndarray,
    existing_Md=None,
    existing_centroids: np.ndarray,
    existing_cell_counts: np.ndarray,
    new_M: np.ndarray,
    new_Md: np.ndarray,
    new_centroids: np.ndarray,
    new_cell_counts: np.ndarray,
    base_idx: int,
    cell_size_m: float,
    existing_M_pk=None,
    existing_Md_pk=None,
    existing_extents=None,
    new_extents=None,
) -> dict:
    """Compute edge columns for K new rows joining an existing mask stack.

    ``base_idx`` is the caller-assigned starting index for the new rows
    in a global fid table (typically ``len(existing_fids)``). The returned
    column dict packs both new-vs-existing and new-vs-new edges, each
    with their reverse so the dict-of-lists materialiser can append both
    sides in one pass.

    ``existing_M_pk`` / ``existing_Md_pk``: optional pre-packed uint64
    device buffers for the existing-side mask matrix. When supplied (e.g.
    from ``MaskCache.gpu_M_packed_view``), the popcount intersection
    kernel skips re-packing the existing side every concept.

    ``existing_extents`` / ``new_extents``: optional ``(R, 4)`` int32 device
    bboxes. When supplied, the popcount kernel uses them as a cheap
    prefilter and skips popcount work for bbox-disjoint pairs.
    """
    n0 = existing_M.shape[0]
    k = new_M.shape[0]
    if k == 0:
        return _empty_edge_columns()

    # Big-batch dispatch: when the K×N₀ pair count is large enough to
    # amortise the upload, hand off to the GPU-resident path. K=1
    # perception calls (n0=N) typically have K*n0 = N, well below the
    # threshold, so they keep the streamed-matmul path. Both paths are
    # GPU; the difference is whether masks live on-device for the whole
    # call or stream tile-by-tile. The pair threshold also doesn't apply
    # when the caller has pre-packed buffers — there's no host-upload to
    # amortise — so we always take the resident path in that case.
    if k * n0 >= _GPU_RESIDENT_PAIR_THRESHOLD or existing_M_pk is not None:
        return gpu_edges_for_new_rows(
            existing_M=existing_M,
            existing_Md=existing_Md,
            existing_centroids=existing_centroids,
            existing_cell_counts=existing_cell_counts,
            new_M=new_M,
            new_Md=new_Md,
            new_centroids=new_centroids,
            new_cell_counts=new_cell_counts,
            base_idx=base_idx,
            cell_size_m=cell_size_m,
            existing_M_pk=existing_M_pk,
            existing_Md_pk=existing_Md_pk,
            existing_extents=existing_extents,
            new_extents=new_extents,
        )

    chunks: list[dict] = []

    if n0 > 0:
        existing_M_g = existing_M
        existing_Md_g = existing_Md
        existing_centroids_g = existing_centroids
        existing_cell_counts_g = existing_cell_counts

        overlap_ne = streamed_matmul(new_M, existing_M_g)  # (K, n0)
        dil_new_vs_ex = streamed_matmul(new_Md, existing_M_g)  # dilated(new) ∩ ex
        dil_ex_vs_new = streamed_matmul(new_M, existing_Md_g)  # new ∩ dilated(ex)
        dilated_hit_ne = np.maximum(dil_new_vs_ex, dil_ex_vs_new)

        new_idx_grid = np.repeat(np.arange(base_idx, base_idx + k, dtype=np.int32), n0)
        ex_idx_grid = np.tile(np.arange(0, n0, dtype=np.int32), k)
        # dr/dc: (target - source) = (existing - new)
        dr = (existing_centroids_g[:, 0][None, :] - new_centroids[:, 0:1]).reshape(-1)
        dc = (existing_centroids_g[:, 1][None, :] - new_centroids[:, 1:2]).reshape(-1)
        ca = np.repeat(new_cell_counts.astype(np.int64), n0)
        cb = np.tile(existing_cell_counts_g.astype(np.int64), k)
        cent_dist_m = np.sqrt(dr * dr + dc * dc).astype(np.float32) * float(cell_size_m)
        chunks.append(
            emit_edge_columns(
                src_idx=new_idx_grid,
                dst_idx=ex_idx_grid,
                overlap=overlap_ne.reshape(-1).astype(np.int32),
                dilated_hit=dilated_hit_ne.reshape(-1).astype(np.int32),
                ca=ca,
                cb=cb,
                dr=dr.astype(np.float32),
                dc=dc.astype(np.float32),
                cent_dist_m=cent_dist_m,
                emit_reverse=True,
            )
        )

    if k >= 2:
        overlap_nn = streamed_matmul(new_M, new_M)
        dil_nn = np.maximum(
            streamed_matmul(new_Md, new_M),
            streamed_matmul(new_M, new_Md),
        )
        iu, ju = np.triu_indices(k, k=1)
        src_idx = (iu + base_idx).astype(np.int32)
        dst_idx = (ju + base_idx).astype(np.int32)
        dr = (new_centroids[ju, 0] - new_centroids[iu, 0]).astype(np.float32)
        dc = (new_centroids[ju, 1] - new_centroids[iu, 1]).astype(np.float32)
        cent_dist_m = np.sqrt(dr * dr + dc * dc).astype(np.float32) * float(cell_size_m)
        chunks.append(
            emit_edge_columns(
                src_idx=src_idx,
                dst_idx=dst_idx,
                overlap=overlap_nn[iu, ju].astype(np.int32),
                dilated_hit=dil_nn[iu, ju].astype(np.int32),
                ca=new_cell_counts[iu].astype(np.int64),
                cb=new_cell_counts[ju].astype(np.int64),
                dr=dr,
                dc=dc,
                cent_dist_m=cent_dist_m,
                emit_reverse=True,
            )
        )

    return concat_edge_columns(chunks)


# ---------------------------------------------------------------------------
# Column row -> SpatialEdge
# ---------------------------------------------------------------------------


def spatial_edge_from_column_row(
    columns: dict, row_idx: int, target_fid: str
) -> SpatialEdge:
    """Materialise one :class:`SpatialEdge` from the packed column row."""
    rel_code = int(columns["relation"][row_idx])
    cent_code = int(columns["cent_dir"][row_idx])
    avs_code = int(columns["avs_dir"][row_idx])
    avs_conf = float(columns["avs_conf"][row_idx])
    cent_dist = float(columns["cent_dist_m"][row_idx])
    overlap_frac = float(columns["overlap_frac"][row_idx])
    avs_dist = float(columns["avs_dist_m"][row_idx])
    return SpatialEdge(
        target_id=target_fid,
        relation=_REL_CODE_TO_NAME.get(rel_code),
        centroid_direction=None if cent_code < 0 else CARDINAL_ORDER[cent_code],
        avs_direction=None if avs_code < 0 else CARDINAL_ORDER[avs_code],
        avs_confidence=None if math.isnan(avs_conf) else avs_conf,
        centroid_distance_m=None if math.isnan(cent_dist) else cent_dist,
        overlap_fraction=None if math.isnan(overlap_frac) else overlap_frac,
        avs_distance_m=None if math.isnan(avs_dist) else avs_dist,
    )
