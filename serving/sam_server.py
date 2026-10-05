"""SAM 3.1 image segmentation server.

A thin HTTP wrapper around the production engine
(``worlds.perception.sam.engine``). Every request runs the SAM 3.1 batched
``model(batch)`` forward: the vision encoder runs once per image and
every concept decoder for the request runs inside that single forward
(the official ``examples/sam3_image_batched_inference.ipynb`` pattern).
The server holds NO model state of its own — all inference goes through
production code, so the daemon always reflects the engine's current
behavior and every optimization lands once, in production code.

Endpoints
---------
``GET /health``
    Liveness, the served identity (``service``, ``model_id``, device) that
    endpoint discovery cross-checks, and VRAM. Reads 503 when free VRAM
    falls below ``SAM_HEALTH_MIN_FREE_GB``. A 200 does not prove CUDA still
    computes: smoke with a real ``/segment``.

``GET /metrics``
    Wait-vs-service profile (JSON). Cumulative ``wait_seconds_sum`` /
    ``service_seconds_sum`` (+ per-endpoint, + max) and the live
    ``waiting`` / ``gpu_inflight`` queue-depth gauges. The bench
    snapshots this t0/tN like vLLM's ``/metrics`` to attribute, per
    run, time spent QUEUED on the serial GPU vs time SAM actually
    computed — the split that decides whether another SAM replica
    helps.

``POST /segment`` (stateless, single image)
    body = {image_b64, concepts, score_threshold, min_area_px,
            max_per_image, resolution}
    response = {detections: [...], image_shape_hw}

``POST /segment_batch`` (stateless, multi-tile)
    body = {images_b64, concepts, score_threshold, min_area_px,
            max_per_image, resolution}
    response = {detections_per_tile: [[...], ...], image_shapes_hw}
    All tiles + concepts run in one chunked ``model(batch)`` forward.

Each detection has the form::

    {
      "label":           str,
      "score":           float,
      "object_id":       int,
      "pixel_bbox_rcrc":  [r0, c0, r1, c1],
      "mask_shape":       [rows, cols],
      "mask_zpacked_b64": str,       # zlib(np.packbits(crop.ravel()))
    }

The mask encoding is :mod:`worlds.util.mask_codec` — the same record the
per-step audit artifact carries, so one decoder reads both.

A single ``threading.Lock`` serializes GPU access; the GPU runs one
forward pass at a time, so requests queue there. A separate bounded
admission semaphore (``SAM_MAX_INFLIGHT``, default 2) is acquired BEFORE
the handler decodes its payload, so at most that many request frames are
base64-decoded + H2D-resident at once on the shared GPU.
This is a memory/backpressure bound, not a throughput change (the GPU is
serial regardless); waiting clients are unaffected since they already
blocked on the GPU lock.

Every GPU request is timed at arrival (admission), GPU-lock acquired,
and forward done, so ``wait`` (queued on the serial GPU) and ``service``
(real SAM compute) are recorded separately and exposed at
``GET /metrics``.
"""

from __future__ import annotations


import base64
import io
import logging
import os
import sys
import threading
import time

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from pathlib import Path
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
except ModuleNotFoundError:
    # python-dotenv is an optional convenience (serve wrappers / sbatch set
    # the env explicitly); a serving env that lacks it must still boot.
    pass

# Repo-relative last resort; WORLDS_REPO env wins (GPU envs that don't
# `pip install -e .` rely on this sys.path bootstrap).
_REPO = os.environ.get(
    "WORLDS_REPO",
    str(Path(__file__).resolve().parents[1]),
)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from serving.serve_request_metrics import (  # noqa: E402
    ReqTimer,
    RequestMetrics,
    register_metrics_route,
)
from worlds.util.mask_codec import encode_mask_record  # noqa: E402

log = logging.getLogger("sam_server")
logging.basicConfig(level=logging.INFO)

_MODEL_ID = os.environ.get("SAM_MODEL_ID", "facebook/sam3.1")
_DEVICE = os.environ.get("SAM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
_DTYPE_STR = os.environ.get("SAM_DTYPE", "bfloat16")

# ── GPU serialization ──
#
# The GPU runs one SAM forward at a time; concurrent requests queue on
# this lock. ``worlds.perception.sam.engine`` keeps the resident model in a
# module singleton, so the lock just bounds concurrent forwards.
_state_lock = threading.Lock()

# ── Admission gate (memory backpressure, not throughput) ──
#
# The GPU forward is already serialized by ``_state_lock`` and the GPU
# does exactly one forward at a time, so a queue cannot raise
# throughput. What the bare lock does NOT bound is how many request
# payloads are base64-decoded + PIL-opened + H2D-copied and held
# resident while their thread blocks on the lock. This bounded semaphore
# is acquired BEFORE decode (via a FastAPI dependency) so at most
# ``_MAX_INFLIGHT`` requests hold a decoded payload simultaneously; the
# rest wait. A long wait (server wedged) returns 503 so a caller is not
# hung forever.
_MAX_INFLIGHT = int(os.environ.get("SAM_MAX_INFLIGHT", "2"))
_INFLIGHT_WAIT_S = float(os.environ.get("SAM_INFLIGHT_WAIT_S", "600"))
_inflight_sem = threading.BoundedSemaphore(max(1, _MAX_INFLIGHT))

# ── Wait-vs-service instrumentation (shared helper) ──
#
# ``serve_request_metrics`` books wait (queued on the serial GPU) and
# service (real SAM compute) and exposes them at ``GET /metrics``. ``t_arrive`` is
# stamped in ``_admission`` so wait_s captures the inflight-semaphore
# wait + the base64/PIL decode that precedes ``_state_lock``; service_s
# is the GPU forward only.
_rm = RequestMetrics("sam", ("segment", "segment_batch"), max_inflight=_MAX_INFLIGHT)


def _admission():
    """FastAPI dependency: bound concurrent decoded-payload residency
    and start the per-request stopwatch (resolved before the handler
    decodes its payload). Blocks up to ``_INFLIGHT_WAIT_S``; on timeout
    raises 503 rather than hang the caller. Yields the ``ReqTimer`` the
    handler's ``_rm.section`` consumes."""
    timer = _rm.begin()
    if not _inflight_sem.acquire(timeout=_INFLIGHT_WAIT_S):
        _rm.admission_timeout()
        raise HTTPException(
            503,
            detail={
                "error": "sam_admission_timeout",
                "waited_s": _INFLIGHT_WAIT_S,
                "max_inflight": _MAX_INFLIGHT,
            },
        )
    try:
        yield timer
    finally:
        _inflight_sem.release()
        _rm.end()


def _detections_to_wire(dets: list) -> list[dict]:
    """Pack a list of ``worlds.perception.sam.engine.SamDetection`` into the
    JSON wire format consumed by the catalog builder. The mask travels as the
    shared bbox-cropped record (:mod:`worlds.util.mask_codec`), the same
    encoding the per-step audit artifact uses. A mask with no pixels carries no
    detection, so it is dropped."""
    out: list[dict] = []
    for d in dets:
        # The engine returns the bbox crop directly in pixel_mask; the codec
        # reduces a full-frame mask itself when a sidecar hands one over.
        record = encode_mask_record(d.pixel_mask, bbox_rcrc=d.pixel_bbox_rcrc)
        if record is None:
            continue
        out.append(
            {
                "label": str(d.label),
                "score": float(d.score),
                "object_id": int(d.object_id),
                **record,
            }
        )
    return out


class SegmentRequest(BaseModel):
    image_b64: str
    concepts: list[str]
    score_threshold: float = 0.3
    min_area_px: int = 32
    max_per_image: int = 64
    resolution: int = 1008


class SegmentBatchRequest(BaseModel):
    images_b64: list[str]
    concepts: list[str]
    score_threshold: float = 0.3
    min_area_px: int = 32
    max_per_image: int = 64
    resolution: int = 1008


app = FastAPI(title="sam3.1-image", version="0.1")


@app.on_event("startup")
async def _widen_threadpool() -> None:
    """Every handler here is a plain ``def`` (admission blocks on the
    semaphore, the forward on ``_state_lock``), so each runs on a thread of
    anyio's default pool -- 40 tokens. A burst past 40 concurrent requests
    parks the rest at the pool, and ``/health`` parks with them: the worker
    reads as hung (0% CPU, ``ep_poll``, connections piling up) while it is
    merely starved (c07 and c02, 2026-09-16, under the baselines' call
    rate). The gate that bounds resident memory is the semaphore, not the
    pool, so the pool can be wide; ``SAM_THREADPOOL_TOKENS`` sets it."""
    import anyio

    anyio.to_thread.current_default_thread_limiter().total_tokens = int(
        os.environ.get("SAM_THREADPOOL_TOKENS", "512")
    )
    log.info("threadpool: %d tokens", anyio.to_thread.current_default_thread_limiter().total_tokens)


@app.on_event("startup")
def _prewarm() -> None:
    """Warm the SAM 3.1 batched-image kernels for the canonical input
    shape so the first per-episode ``/segment`` call doesn't pay the cold
    cost. Fires one batched forward against a black frame for a small
    canonical concept set, which loads the checkpoint and caches the
    vision-encoder / text-encoder / DETR-decoder / mask-decoder kernels.

    Skipped when ``SAM_PREWARM=0``. Errors are logged and swallowed —
    failure to prewarm should not block the server's readiness."""
    if os.environ.get("SAM_PREWARM", "1") == "0":
        log.info("prewarm: skipped (SAM_PREWARM=0)")
        return
    if not torch.cuda.is_available():
        log.info("prewarm: skipped (no CUDA)")
        return
    try:
        from worlds.perception.sam.engine import segment as _prod_segment

        H = int(os.environ.get("SAM_PREWARM_H", "720"))
        W = int(os.environ.get("SAM_PREWARM_W", "1280"))
        warm_concepts = ["car", "building", "road"]
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        with _state_lock:
            _ = _prod_segment(
                rgb,
                warm_concepts,
                device=_DEVICE,
                score_threshold=0.3,
                min_area_px=32,
                max_per_image=4,
            )
        log.info(
            "prewarm: SAM 3.1 batched image path warm (HxW=%dx%d, n_concepts=%d)",
            H,
            W,
            len(warm_concepts),
        )
    except Exception as exc:
        log.warning("prewarm: failed (%s); continuing without warmup", exc)


@app.get("/health")
def health() -> dict:
    import socket as _socket

    # Read-only VRAM telemetry so a profiling harness can poll peak/used
    # over a greedy prefetch pass without scraping nvidia-smi. Pure read
    # of torch.cuda counters — no allocation, no reset, no behavior
    # change on the inference path.
    vram: dict[str, float] = {}
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            vram = {
                "used_gb": round((total_b - free_b) / (1024**3), 3),
                "free_gb": round(free_b / (1024**3), 3),
                "total_gb": round(total_b / (1024**3), 3),
                "torch_allocated_gb": round(
                    torch.cuda.memory_allocated() / (1024**3), 3
                ),
                "torch_max_allocated_gb": round(
                    torch.cuda.max_memory_allocated() / (1024**3), 3
                ),
            }
        except (RuntimeError, AssertionError):
            vram = {}
    payload = {
        "ok": True,
        # Served-identity field: endpoint discovery
        # (worlds.llm.endpoint_spec, case i) cross-checks this so a
        # foreign server answering 200 on the SAM port aborts the run at
        # startup instead of producing silently-wrong perception.
        "service": "sam",
        "version": "sam3.1-image",
        "host_id": _socket.gethostname().lower(),
        "device": str(_DEVICE),
        "dtype": _DTYPE_STR,
        "model_id": _MODEL_ID,
        "vram": vram,
    }
    # Capability floor: a leak-wedged server (measured: 13 MB free behind
    # a 200 /health) must READ down — gates and clients treat the wedge as
    # an outage instead of feeding renders that hang. The floor sits below
    # the external watchdog's 1.5 GB requeue threshold so healing acts
    # first and the floor only catches a truly wedged server.
    _floor = float(os.environ.get("SAM_HEALTH_MIN_FREE_GB", "1.0"))
    if vram and vram.get("free_gb", _floor + 1.0) < _floor:
        payload["ok"] = False
        payload["wedged"] = f"free_gb {vram['free_gb']} < floor {_floor}"
        raise HTTPException(status_code=503, detail=payload)
    return payload


# GET /metrics — wait-vs-service JSON snapshot (shared schema). The
# bench snapshots it t0/tN like vLLM's /metrics and diffs it.
register_metrics_route(app, _rm)


@app.post("/segment")
def segment(req: SegmentRequest, _t: ReqTimer = Depends(_admission)) -> dict:
    """Stateless image-mode segmentation.

    Thin HTTP wrapper around the production engine
    (``worlds.perception.sam.engine.segment``): one SAM 3.1 ``model(batch)``
    forward, encoder once + every concept decoder in the same forward.
    """
    from worlds.perception.sam.engine import segment as _prod_segment

    png = base64.b64decode(req.image_b64)
    img = Image.open(io.BytesIO(png)).convert("RGB")
    rgb = np.array(img, dtype=np.uint8)
    H, W = rgb.shape[:2]

    cuda_ok = torch.cuda.is_available()
    before_alloc = 0
    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()
        before_alloc = torch.cuda.memory_allocated()

    with _rm.section(_t, "segment", _state_lock):
        engine_dets = _prod_segment(
            rgb,
            list(req.concepts),
            device=_DEVICE,
            score_threshold=req.score_threshold,
            min_area_px=req.min_area_px,
            max_per_image=req.max_per_image,
            resolution=req.resolution,
        )
    detections = _detections_to_wire(engine_dets)

    if cuda_ok:
        peak = torch.cuda.max_memory_allocated()
        log.info(
            "segment concepts=%d (%s) HxW=%dx%d "
            "before=%.2fGiB peak=%.2fGiB delta=%.2fGiB ndet=%d "
            "wait=%.2fs svc=%.2fs",
            len(req.concepts),
            ",".join(req.concepts)[:120],
            H,
            W,
            before_alloc / (1024**3),
            peak / (1024**3),
            (peak - before_alloc) / (1024**3),
            len(detections),
            _t._t_lock - _t.t_arrive,
            time.perf_counter() - _t._t_lock,
        )
    return {"detections": detections, "image_shape_hw": [int(H), int(W)]}


@app.post("/segment_batch")
def segment_batch(req: SegmentBatchRequest, _t: ReqTimer = Depends(_admission)) -> dict:
    """Image-mode segmentation across a list of equally-sized tiles.

    **QUARANTINED — not equivalent to ``/segment``. No perception path may
    call this.** Batch composition changes a tile's own detections, measured
    on the same 9 tiles, repeatable across runs (so not nondeterminism):

    ==========================  ================================
    call                        total detections
    ==========================  ================================
    ``/segment`` per tile       734
    ``/segment_batch`` size 1   734, per-tile identical
    ``/segment_batch`` size 2   729
    ``/segment_batch`` size 3   729
    ``/segment_batch`` size 9   734, but DIFFERENT per tile
    ==========================  ================================

    Size 9 reaching the same TOTAL by coincidence is the trap: a count check
    would have passed it. Size 1 agreeing exactly localizes the effect to the
    batching rather than the model. It is also 2.3x SLOWER than tile fan-out,
    so there is no speed argument for taking the risk.

    The mechanism is unlocated — see
    ``worlds.perception.sam.engine.segment_batch``, which carries the reading
    and why the ``backbone_out`` slicing an earlier note blamed does not
    exist.

    Kept rather than deleted: the encoder sharing is a real optimization. A
    fix must show per-tile equivalence with ``/segment`` at EVERY batch size
    before any client is pointed here.

    Delegates to ``worlds.perception.sam.engine.segment_batch``, which runs
    all tiles + concepts through one chunked ``model(batch)`` forward."""
    if not req.images_b64:
        return {"detections_per_tile": [], "image_shapes_hw": []}

    rgb_tiles: list[np.ndarray] = []
    shapes: list[list[int]] = []
    for b64 in req.images_b64:
        png = base64.b64decode(b64)
        img = Image.open(io.BytesIO(png)).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        rgb_tiles.append(arr)
        shapes.append([int(arr.shape[0]), int(arr.shape[1])])

    cuda_ok = torch.cuda.is_available()
    before_alloc = 0
    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()
        before_alloc = torch.cuda.memory_allocated()

    from worlds.perception.sam.engine import segment_batch as _prod_segment_batch

    with _rm.section(_t, "segment_batch", _state_lock):
        engine_per_tile = _prod_segment_batch(
            rgb_tiles,
            list(req.concepts),
            device=_DEVICE,
            score_threshold=req.score_threshold,
            min_area_px=req.min_area_px,
            max_per_image=req.max_per_image,
            resolution=req.resolution,
        )
    per_tile = [_detections_to_wire(dets) for dets in engine_per_tile]

    if cuda_ok:
        peak = torch.cuda.max_memory_allocated()
        ndet_total = sum(len(t) for t in per_tile)
        log.info(
            "segment_batch B=%d concepts=%d (%s) tile_HxW=%dx%d "
            "before=%.2fGiB peak=%.2fGiB delta=%.2fGiB ndet=%d "
            "wait=%.2fs svc=%.2fs",
            len(rgb_tiles),
            len(req.concepts),
            ",".join(req.concepts)[:120],
            shapes[0][0],
            shapes[0][1],
            before_alloc / (1024**3),
            peak / (1024**3),
            (peak - before_alloc) / (1024**3),
            ndet_total,
            _t._t_lock - _t.t_arrive,
            time.perf_counter() - _t._t_lock,
        )
    return {"detections_per_tile": per_tile, "image_shapes_hw": shapes}
