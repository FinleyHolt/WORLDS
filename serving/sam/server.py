"""SAM 3.1 image segmentation server.

A thin HTTP wrapper around the production engine
(``serving.sam.sam3_1_engine``). Every request runs the SAM 3.1 batched
``model(batch)`` forward: the vision encoder runs once per image and
every concept decoder for the request runs inside that single forward
(the official ``examples/sam3_image_batched_inference.ipynb`` pattern).
The server holds NO model state of its own; all inference goes through
production code, so the daemon always reflects the engine's current
behaviour and every optimisation lands once, in production code.

Endpoints
---------
``GET /health``
    {"ok", "version", "device", "dtype", "model_id", "vram"}

``GET /metrics``
    Wait-vs-service profile (JSON). Cumulative ``wait_seconds_sum`` /
    ``service_seconds_sum`` (+ per-endpoint, + max) and the live
    ``waiting`` / ``gpu_inflight`` queue-depth gauges. The bench
    snapshots this t0/tN like vLLM's ``/metrics`` to attribute, per
    run, time spent QUEUED on the serial GPU vs time SAM actually
    computed: the split that decides whether another SAM replica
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
      "pixel_bbox_rcrc": [r0, c0, r1, c1],
      "mask_packed_b64": str,        # np.packbits(crop.ravel())
      "mask_shape":      [rows, cols],
    }

A single ``threading.Lock`` serialises GPU access; the GPU runs one
forward pass at a time, so requests queue there. A separate bounded
admission semaphore (``SAM_MAX_INFLIGHT``, default 2) is acquired BEFORE
the handler decodes its payload, so at most that many request frames are
base64-decoded + H2D-resident at once on the GPU.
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
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

# Make ``serving.sam.*`` importable when uvicorn is launched from an
# arbitrary cwd: the repo root is two levels up from this file.
_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from serving.sam.serve_request_metrics import (  # noqa: E402
    ReqTimer,
    RequestMetrics,
    register_metrics_route,
)

log = logging.getLogger("sam3_1_unified_server")
logging.basicConfig(level=logging.INFO)

_MODEL_ID = os.environ.get("SAM_MODEL_ID", "facebook/sam3.1")
_DEVICE = os.environ.get("SAM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
_DTYPE_STR = os.environ.get("SAM_DTYPE", "bfloat16")

# ── GPU serialisation ──
#
# The GPU runs one SAM forward at a time; concurrent requests queue on
# this lock. ``serving.sam.sam3_1_engine`` keeps the resident model in a
# module singleton, so the lock just bounds concurrent forwards.
_state_lock = threading.Lock()

# ── Admission gate (memory backpressure, not throughput) ──
#
# The GPU forward is already serialised by ``_state_lock`` and the GPU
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
# service (real SAM compute), and exposes them at ``GET /metrics``.
# ``t_arrive`` is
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
    """Pack a list of ``serving.sam.sam3_1_engine.SamDetection`` into the
    JSON wire format consumed by the catalogue builder. Mask is
    bbox-cropped + bit-packed; bbox coords are absolute in the input
    image's pixel space."""
    out: list[dict] = []
    for d in dets:
        r0, c0, r1, c1 = d.pixel_bbox_rcrc
        crop_mask = np.asarray(d.pixel_mask, dtype=bool)
        if crop_mask.ndim == 3:
            crop_mask = crop_mask[0]
        if not crop_mask.any():
            continue
        # The engine returns the bbox crop directly in pixel_mask. If
        # something hands us a full-frame mask, reduce it to the bbox.
        if crop_mask.shape != (r1 - r0 + 1, c1 - c0 + 1):
            crop_mask = crop_mask[r0 : r1 + 1, c0 : c1 + 1]
        packed = np.packbits(crop_mask.astype(bool).ravel())
        out.append(
            {
                "label": str(d.label),
                "score": float(d.score),
                "object_id": int(d.object_id),
                "pixel_bbox_rcrc": [int(r0), int(c0), int(r1), int(c1)],
                "mask_packed_b64": base64.b64encode(packed.tobytes()).decode("ascii"),
                "mask_shape": [int(crop_mask.shape[0]), int(crop_mask.shape[1])],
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
def _prewarm() -> None:
    """Warm the SAM 3.1 batched-image kernels for the canonical input
    shape so the first per-episode ``/segment`` call doesn't pay the cold
    cost. Fires one batched forward against a black frame for a small
    canonical concept set, which loads the checkpoint and caches the
    vision-encoder / text-encoder / DETR-decoder / mask-decoder kernels.

    Skipped when ``SAM_PREWARM=0``.

    A prewarm failure is FATAL. It runs one forward against a black frame
    at startup with nothing else on the GPU, so there is no transient
    condition it can legitimately hit: if it fails, the install cannot
    segment at all (missing engine module, missing checkpoint, wrong
    CUDA build). Swallowing it is worse than crashing, because
    ``/health`` does not exercise the engine -- the server would report
    ready, ``worlds-bench`` would run to completion, every ``/segment``
    would raise, and the benchmark would report a plausible-looking SR
    with perception dead and no error anywhere the user can see. Fail
    here instead, where the message names the cause."""
    if os.environ.get("SAM_PREWARM", "1") == "0":
        log.info("prewarm: skipped (SAM_PREWARM=0)")
        return
    if not torch.cuda.is_available():
        log.info("prewarm: skipped (no CUDA)")
        return
    try:
        from serving.sam.sam3_1_engine import segment as _prod_segment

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
        raise RuntimeError(
            f"SAM 3.1 prewarm failed: {exc}. This install cannot segment; "
            f"refusing to serve rather than return zero detections for "
            f"every frame. Check the serving env (serving/sam/environment.yml), "
            f"HF_TOKEN for the gated facebook/sam3.1 weights, and the CUDA "
            f"build. Set SAM_PREWARM=0 only if you know the engine works."
        ) from exc


@app.get("/health")
def health() -> dict:
    import socket as _socket

    # Read-only VRAM telemetry so a profiling harness can poll peak/used
    # over a greedy prefetch pass without scraping nvidia-smi. Pure read
    # of torch.cuda counters: no allocation, no reset, no behaviour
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
    return {
        "ok": True,
        "version": "sam3.1-image",
        "host_id": _socket.gethostname().lower(),
        "device": str(_DEVICE),
        "dtype": _DTYPE_STR,
        "model_id": _MODEL_ID,
        "vram": vram,
    }


# GET /metrics: wait-vs-service JSON snapshot (shared schema). The
# bench snapshots it t0/tN like vLLM's /metrics and diffs it.
register_metrics_route(app, _rm)


@app.post("/segment")
def segment(req: SegmentRequest, _t: ReqTimer = Depends(_admission)) -> dict:
    """Stateless image-mode segmentation.

    Thin HTTP wrapper around the production engine
    (``serving.sam.sam3_1_engine.segment``): one SAM 3.1 ``model(batch)``
    forward, encoder once + every concept decoder in the same forward.
    """
    from serving.sam.sam3_1_engine import segment as _prod_segment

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

    Delegates to ``serving.sam.sam3_1_engine.segment_batch``, which runs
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

    from serving.sam.sam3_1_engine import segment_batch as _prod_segment_batch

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
