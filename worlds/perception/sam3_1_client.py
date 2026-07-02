"""HTTP client for the SAM 3.1 persistent server.

When ``SAM_SERVER_URL`` is set, ``perception.sam3_1_engine.segment`` routes
through this client instead of loading the model in the calling process.
Skips the ~16 s cold-start per ``python -m perception.cli sam`` invocation;
N reasoners share one warmed model.

``SAM_SERVER_URL`` accepts a comma-separated list of replica base URLs
(e.g. ``http://127.0.0.1:8772,http://127.0.0.1:8773`` for two
GPU-pinned replicas). Each ``/segment`` / ``/segment_batch`` call is
stateless and each server serialises GPU access internally, so the
client picks a healthy replica at random (spreading the stream evenly
with no shared counter — the runner forks worker processes). It is
health-aware: a replica that errors with a transport fault or 5xx is
marked down for ``SAM_SERVER_COOLDOWN_S`` (default 30 s) and the call
fails over to another replica; cooled-down replicas are only tried
last, as a fallback, so a transient all-down never hard-fails and a
lost node degrades gracefully instead of erroring ~1/N of all calls.
A 4xx is a client/payload bug and is raised immediately (no failover,
no cooldown). A single URL (no comma) resolves to that URL unchanged.
The full concept list still goes to one replica per call (do not split
a concept list across parallel HTTP calls).

Wire format mirrors the SAM service (``serving/sam/server.py``):
bbox-cropped, bit-packed bool masks. The client decodes each detection
back into a ``SamDetection`` whose ``pixel_mask`` is the bbox crop, so
downstream consumers do not care whether the call went local or remote.
"""

from __future__ import annotations

import base64
import io
import os
import random
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from worlds.perception.sam_types import SamDetection


_DEFAULT_TIMEOUT_S = float(os.environ.get("SAM_SERVER_TIMEOUT_S", "120"))
_COOLDOWN_S = float(os.environ.get("SAM_SERVER_COOLDOWN_S", "30"))

# Per-process replica health: url -> monotonic time the cooldown ends.
# Per-process is the right scope — the runner forks worker processes,
# each keeps its own view; random pick still spreads load across them.
_DOWN: dict[str, float] = {}
_DOWN_LOCK = threading.Lock()


def _server_urls() -> list[str]:
    """Parse ``SAM_SERVER_URL`` into a list of replica base URLs.

    Comma-separated; each entry stripped and ``rstrip("/")``-normalised;
    empties dropped. Returns ``[]`` when unset/empty.
    """
    raw = os.environ.get("SAM_SERVER_URL") or ""
    return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]


def _mark_down(url: str) -> None:
    with _DOWN_LOCK:
        _DOWN[url] = time.monotonic() + _COOLDOWN_S


def _mark_up(url: str) -> None:
    if not _DOWN:
        return
    with _DOWN_LOCK:
        _DOWN.pop(url, None)


def _candidate_order() -> list[str]:
    """Replicas to try, in order: healthy ones first (shuffled), then
    cooled-down ones (shuffled) as a fallback so a transient all-down
    never hard-fails. One or zero URLs: returned as-is."""
    urls = _server_urls()
    if len(urls) <= 1:
        return urls
    now = time.monotonic()
    with _DOWN_LOCK:
        healthy = [u for u in urls if _DOWN.get(u, 0.0) <= now]
        cooled = [u for u in urls if _DOWN.get(u, 0.0) > now]
    random.shuffle(healthy)
    random.shuffle(cooled)
    return healthy + cooled


def _post_with_failover(
    path: str, payload: dict, timeout_s: float, server_url: str | None
) -> Any:
    """POST ``path`` to a healthy replica, failing over on transport /
    5xx errors. An explicit ``server_url`` pins the call (no failover,
    caller's choice). A 4xx is raised immediately (client/payload bug,
    not an outage). Raises the last error when every replica fails."""
    import requests

    if server_url:
        u = server_url.rstrip("/")
        resp = requests.post(f"{u}{path}", json=payload, timeout=timeout_s)
        resp.raise_for_status()
        return resp
    cands = _candidate_order()
    if not cands:
        raise RuntimeError(f"{path} requires SAM_SERVER_URL or an explicit server_url")
    last_exc: Exception | None = None
    for u in cands:
        u = u.rstrip("/")
        try:
            resp = requests.post(f"{u}{path}", json=payload, timeout=timeout_s)
        except requests.exceptions.RequestException as exc:
            _mark_down(u)
            last_exc = exc
            continue
        if resp.status_code >= 500:
            _mark_down(u)
            last_exc = requests.exceptions.HTTPError(
                f"{u}{path} -> {resp.status_code}", response=resp
            )
            continue
        resp.raise_for_status()  # 4xx: client bug — do not mask/failover
        _mark_up(u)
        return resp
    assert last_exc is not None
    raise last_exc


def _encode_rgb_png(rgb: np.ndarray) -> str:
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_detection(rec: dict) -> SamDetection:
    r0, c0, r1, c1 = (int(v) for v in rec["pixel_bbox_rcrc"])
    rows, cols = (int(v) for v in rec["mask_shape"])
    packed = np.frombuffer(
        base64.b64decode(rec["mask_packed_b64"]),
        dtype=np.uint8,
    )
    bits = np.unpackbits(packed)[: rows * cols]
    mask = bits.astype(bool).reshape(rows, cols)
    return SamDetection(
        label=str(rec["label"]),
        score=float(rec["score"]),
        pixel_mask=mask,
        pixel_bbox_rcrc=(r0, c0, r1, c1),
        object_id=int(rec["object_id"]),
    )


def segment_via_server(
    rgb: np.ndarray,
    concepts: list[str],
    *,
    server_url: str | None = None,
    score_threshold: float = 0.3,
    min_area_px: int = 32,
    max_per_image: int = 64,
    resolution: int = 1008,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    **_unused: Any,
) -> list[SamDetection]:
    """POST a tile + concept list to the SAM 3.1 server, decode the
    detections back into ``SamDetection`` objects with bbox-cropped
    ``pixel_mask``."""
    if not concepts:
        return []
    payload = {
        "image_b64": _encode_rgb_png(rgb),
        "concepts": list(concepts),
        "score_threshold": float(score_threshold),
        "min_area_px": int(min_area_px),
        "max_per_image": int(max_per_image),
        "resolution": int(resolution),
    }
    resp = _post_with_failover("/segment", payload, timeout_s, server_url)
    data = resp.json()
    return [_decode_detection(rec) for rec in data.get("detections", [])]


def segment_batch_via_server(
    rgb_tiles: list[np.ndarray],
    concepts: list[str],
    *,
    server_url: str | None = None,
    score_threshold: float = 0.3,
    min_area_px: int = 32,
    max_per_image: int = 64,
    resolution: int = 1008,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    **_unused: Any,
) -> list[list[SamDetection]]:
    """POST a batch of equal-size tiles + one shared concept list.

    The server runs the SAM vision encoder once across the stacked
    batch (``set_image_batch``) and decodes each (tile, concept) pair
    against the cached backbone. Returns a list aligned with
    ``rgb_tiles``: ``out[i]`` is the detections for tile ``i`` in
    tile-local pixel coords (same contract as ``segment_via_server``
    for one tile).
    """
    if not rgb_tiles:
        return []
    if not concepts:
        return [[] for _ in rgb_tiles]
    payload = {
        "images_b64": [_encode_rgb_png(t) for t in rgb_tiles],
        "concepts": list(concepts),
        "score_threshold": float(score_threshold),
        "min_area_px": int(min_area_px),
        "max_per_image": int(max_per_image),
        "resolution": int(resolution),
    }
    resp = _post_with_failover("/segment_batch", payload, timeout_s, server_url)
    data = resp.json()
    return [
        [_decode_detection(rec) for rec in tile_recs]
        for tile_recs in data.get("detections_per_tile", [])
    ]


