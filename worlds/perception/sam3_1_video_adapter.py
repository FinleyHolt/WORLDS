"""SAM 3.1 image adapter — server-only.

Per-frame POST to the SAM 3.1 server's ``/segment`` endpoint
(``serving/sam/server.py``). Every call runs the SAM 3.1
batched ``model(batch)`` forward: the vision encoder runs once per image
and every concept decoder runs inside that single forward. The client
receives bbox + bit-packed mask, projects to world coords, and extracts
visual attrs locally so the wire payload stays small. Stable object
identity across an episode comes from the world-space tracker, not from
a SAM session.

``SAM_VIDEO_SERVER_URL`` is the canonical endpoint. Default is
``http://127.0.0.1:8772`` (the laptop SAM 3.1 server).
"""

from __future__ import annotations

import base64
import io
import os
import random
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from worlds.perception.base import DetectedObject
from worlds.perception.class_hint import resolve_class_hint
from worlds.perception.concepts import ConceptProvider
from worlds.perception.geolocate import (
    project_mask_to_world_ortho,
    voxelize_world_cloud,
)
from worlds.perception.observation import Observation

DEFAULT_SAM_VIDEO_SERVER_URL = "http://127.0.0.1:8772"

# SAM 3.1's vision encoder ingests at this resolution after the server's
# RandomResize+pad transform. Sending a 4K frame over the wire wastes
# bandwidth (one PNG-encoded 3840×2160 frame is ~4-8 MB) when the
# encoder collapses it to 1008×1008 anyway. We aspect-preserve resize
# + letterbox-pad on the client so the wire payload is ~200-400 KB and
# the server sees identical pixels.
_SAM_INPUT_SIZE = 1008


def _endpoints() -> list[str]:
    """``SAM_VIDEO_SERVER_URL`` as a list of replica base URLs.

    Mirrors ``sam3_1_client``: a comma-separated value spreads the
    stateless ``/segment`` calls across replicas; a single URL (no
    comma) resolves to that one URL unchanged.
    """
    raw = os.environ.get("SAM_VIDEO_SERVER_URL", DEFAULT_SAM_VIDEO_SERVER_URL)
    eps = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return eps or [DEFAULT_SAM_VIDEO_SERVER_URL]


def _pick_url() -> str:
    """Random replica per call for the stateless ``/segment`` endpoint. A
    multi-replica ``SAM_VIDEO_SERVER_URL`` then load-balances per frame
    instead of funnelling every flight frame to one GPU (which idles the
    other SAM replicas and caps perception throughput at one replica)."""
    return random.choice(_endpoints())


def _post_segment_avoid_stale_pool(*, picker, json_body) -> dict | None:
    """Stateless POST per call that bypasses the urllib3 connection pool.

    Three layers of pool-avoidance:

    1. ``with requests.Session()`` per call — empty pool at start, closed
       at end, so no idle socket ever lives across two calls in this
       process.
    2. ``HTTPAdapter(pool_connections=1, pool_maxsize=1)`` — a different
       module (e.g. a global ``Session`` someone else mounted) cannot
       inject a pooled socket; the per-call session owns its own
       single-slot pool.
    3. ``Connection: close`` — the server closes its half too, so even
       a tunnel/load-balancer hop that wants to cache a socket sees a
       proper FIN and doesn't try to reuse it next round.

    On top of that, ``Retry`` is configured to retry POST (``urllib3``'s
    default ``allowed_methods`` excludes POST, which is what causes the
    3-retry loop above to fail identically across attempts). 4xx surfaces
    immediately (client bug); transport errors and 5xx fail over to a
    fresh replica via ``picker()``.

    Returns the parsed JSON payload, or ``None`` on terminal failure.
    """
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status_forcelist=(502, 503, 504),
        allowed_methods=frozenset({"POST", "GET"}),
        backoff_factor=0.3,
        raise_on_status=False,
    )
    headers = {"Connection": "close"}
    last_exc: Exception | None = None
    for attempt in range(3):
        url = picker() + "/segment"
        try:
            with requests.Session() as s:
                adapter = HTTPAdapter(
                    max_retries=retry, pool_connections=1, pool_maxsize=1
                )
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                resp = s.post(url, json=json_body, headers=headers, timeout=120)
                if 400 <= resp.status_code < 500:
                    print(
                        f"[sam3_1_video] /segment 4xx at {url}: "
                        f"{resp.status_code} {resp.text[:200]}",
                        flush=True,
                    )
                    return None
                resp.raise_for_status()
                return resp.json()
        except requests.exceptions.RequestException as e:
            last_exc = e
        if attempt < 2:
            time.sleep(0.5 * (attempt + 1))
    print(
        f"[sam3_1_video] /segment call failed after 3 attempts "
        f"(stale-pool avoidance active): {last_exc}",
        flush=True,
    )
    return None




def _letterbox_to_sam(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving resize + center-pad to ``_SAM_INPUT_SIZE``.

    Returns ``(canvas, scale, pad_top, pad_left)`` where ``canvas`` is
    the 1008×1008 ``uint8`` letterboxed image, ``scale`` is the linear
    factor mapping original pixel coords to letterboxed-frame pixel
    coords (i.e. ``new = scale*orig + pad``), and ``pad_top`` /
    ``pad_left`` are the black-bar offsets in the letterboxed frame.
    Use the inverse to map detection coords back to the original frame.
    """
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return (
            np.zeros((_SAM_INPUT_SIZE, _SAM_INPUT_SIZE, 3), dtype=np.uint8),
            1.0,
            0,
            0,
        )
    scale = float(_SAM_INPUT_SIZE) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray(rgb.astype(np.uint8)).resize(
            (new_w, new_h), resample=Image.Resampling.BILINEAR
        )
    )
    canvas = np.zeros((_SAM_INPUT_SIZE, _SAM_INPUT_SIZE, 3), dtype=np.uint8)
    pad_top = (_SAM_INPUT_SIZE - new_h) // 2
    pad_left = (_SAM_INPUT_SIZE - new_w) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, scale, pad_top, pad_left


@dataclass
class Sam3_1VideoConceptsAdapter:
    """Adapter onto the SAM 3.1 image server (stateless ``/segment``).

    Three call surfaces, all stateless image mode:

    - ``detect()`` — single frame. POSTs ``/segment``.
    - ``detect_continuous()`` — single frame, same path as ``detect()``.
      Kept as a distinct entry point for the per-episode main loop;
      cross-frame object identity comes from the world-space tracker,
      not a SAM session.

    Every call ships the full unified concept list per the
    SAM-batched-concept rule: the encoder runs once and every concept
    decoder runs in the same forward.
    """

    concept_provider: ConceptProvider
    model_id: str = "facebook/sam3.1"
    device: str = "cuda"
    score_threshold: float = 0.3
    min_area_px: int = 16
    max_per_step: int = 64
    dtype: str = "bfloat16"

    def reset(self) -> None:
        """Episode-boundary hook.

        Image mode is stateless (no server-side session to drop), so this
        is a no-op kept for API compatibility with callers that reset the
        adapter between episodes.
        """

    def detect(
        self,
        obs: Observation,
        pose_xy: tuple[float, float],
        instruction_hint: str | None = None,
    ) -> list[DetectedObject]:
        """Stateless image-mode detection via ``POST /segment``.

        No session_id, no masklet tracking. Use for disjoint frames —
        the quick-parallel sweep over precomputed anchor cursors is the
        canonical caller, where the drone teleports between cursors and
        video-mode tracking would just produce noise.
        """
        del pose_xy  # obs.ortho_view_corners_xy drives the projection
        if obs.rgb is None:
            return []
        if obs.ortho_view_corners_xy is None:
            raise ValueError(
                "Sam3_1VideoConceptsAdapter.detect requires "
                "obs.ortho_view_corners_xy (citynav_native)"
            )
        concepts_list = self.concept_provider.concepts_for(obs, instruction_hint)
        if not concepts_list:
            return []
        return self._segment_image_via_server(obs, list(concepts_list))

    def detect_continuous(
        self,
        obs: Observation,
        *,
        instruction_hint: str | None = None,
    ) -> list[DetectedObject]:
        """Single-sensor image-mode ``/segment``.

        Posts one ``/segment`` with the full concept list (SAM-batched-
        concept rule). World geometry comes from the orthographic
        projection over ``obs.ortho_view_corners_xy``. Cross-frame
        object identity comes from the world-space tracker, not from a
        SAM session.
        """
        if obs.rgb is None:
            return []
        if obs.ortho_view_corners_xy is None:
            raise ValueError(
                "Sam3_1VideoConceptsAdapter.detect_continuous requires "
                "obs.ortho_view_corners_xy (citynav_native)"
            )
        concepts_list = self.concept_provider.concepts_for(obs, instruction_hint)
        if not concepts_list:
            return []
        return self._segment_image_via_server(obs, list(concepts_list))

    def _segment_image_via_server(
        self,
        obs: Observation,
        concepts: list[str],
    ) -> list[DetectedObject]:
        """Stateless image-mode call to ``POST /segment``.

        Wire format mirrors ``/detect``'s detections list (same
        bbox+mask+label+score schema); the only protocol-level
        difference is that ``/segment`` carries no session and returns
        no ``frame_index``. Used by the quick-parallel sweep and any
        other disjoint-frame caller.
        """
        rgb = obs.rgb
        assert rgb is not None

        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        canvas, scale, pad_top, pad_left = _letterbox_to_sam(rgb)
        png_buf = io.BytesIO()
        Image.fromarray(canvas).save(png_buf, format="PNG")
        json_body = {
            "image_b64": base64.b64encode(png_buf.getvalue()).decode("ascii"),
            "concepts": concepts,
            "score_threshold": float(self.score_threshold),
            "min_area_px": int(self.min_area_px),
            "max_per_image": int(self.max_per_step),
            "resolution": _SAM_INPUT_SIZE,
        }
        # Stateless POST per call to defeat urllib3 stale-pool RSTs in the
        # long-running runner. Default ``requests`` Session pools sockets
        # per host; idle pool entries sit through the multi-minute compile
        # phase, the tunnel / FastAPI server reaps them (RST not FIN),
        # urllib3 can't detect half-closed state, and every POST blows up
        # with ``ConnectionReset(104)`` across all retries and all replicas
        # — a fresh process has an empty pool which is why isolated
        # reproducers always succeed. See urllib3#944, urllib3#2751,
        # urllib3#1301, requests#4937. Fix: per-call ``with
        # requests.Session()`` (empty pool), pool size 1 (nothing else in
        # the process can poison it), an explicit ``Retry`` that does NOT
        # default-exclude POST, and ``Connection: close`` so the server
        # also closes fresh.
        payload = _post_segment_avoid_stale_pool(picker=_pick_url, json_body=json_body)
        if payload is None:
            return []
        return self._decode_payload_to_detections(
            payload,
            obs=obs,
            scale=scale,
            pad_top=pad_top,
            pad_left=pad_left,
            orig_HW=(orig_h, orig_w),
            source_tier="sam3_1_image",
            frame_index_override=-1,
        )

    def _decode_payload_to_detections(
        self,
        payload: dict,
        *,
        obs: Observation,
        scale: float,
        pad_top: int,
        pad_left: int,
        orig_HW: tuple[int, int],
        source_tier: str,
        frame_index_override: int | None,
    ) -> list[DetectedObject]:
        """Shared decode for /segment and /detect wire payloads.

        Inverts the letterbox, projects each mask through obs.depth,
        and packs the result into a ``DetectedObject``. Image-mode
        callers pass ``frame_index_override=-1`` and
        ``source_tier="sam3_1_image"``; video-mode callers pass
        ``None`` (read from payload) and ``"sam3_1_video"``.
        """
        orig_h, orig_w = orig_HW
        wire_H, wire_W = payload.get(
            "image_shape_hw", [_SAM_INPUT_SIZE, _SAM_INPUT_SIZE]
        )
        frame_index = (
            int(payload.get("frame_index", -1))
            if frame_index_override is None
            else int(frame_index_override)
        )

        out: list[DetectedObject] = []
        for det_idx, det in enumerate(payload.get("detections", [])):
            r0, c0, r1, c1 = det["pixel_bbox_rcrc"]
            crop_shape = tuple(det["mask_shape"])
            packed = base64.b64decode(det["mask_packed_b64"])
            crop = (
                np.unpackbits(
                    np.frombuffer(packed, dtype=np.uint8),
                    count=int(crop_shape[0] * crop_shape[1]),
                )
                .reshape(crop_shape)
                .astype(bool)
            )
            # Place the mask back into the wire-frame canvas first.
            wire_full = np.zeros((wire_H, wire_W), dtype=bool)
            r1c = min(r1 + 1, wire_H)
            c1c = min(c1 + 1, wire_W)
            wire_full[r0:r1c, c0:c1c] = crop[: r1c - r0, : c1c - c0]
            # Strip the letterbox pads and resize back to original frame.
            new_h = max(1, int(round(orig_h * scale)))
            new_w = max(1, int(round(orig_w * scale)))
            inner = wire_full[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            if inner.shape[0] != new_h or inner.shape[1] != new_w:
                # Defensive: keep arrays consistent under odd shapes.
                inner = inner[:new_h, :new_w]
            full = (
                np.asarray(
                    Image.fromarray(inner.astype(np.uint8) * 255).resize(
                        (orig_w, orig_h), resample=Image.Resampling.NEAREST
                    )
                )
                > 0
            )
            area = int(full.sum())
            if area < self.min_area_px:
                continue
            rs, cs = np.where(full)
            # Reconstruct an axis-aligned bbox in original-frame coords
            # for downstream consumers (replaces the wire-frame bbox).
            r0 = int(rs.min())
            c0 = int(cs.min())
            r1 = int(rs.max())
            c1 = int(cs.max())
            # Real depth or no detection: the projection drops the
            # detection when fewer than ``PERCEPTION_MIN_VALID_DEPTH_PIXELS``
            # pixels have finite, in-range depth. The orthographic
            # (citynav_native) projection inverts the yaw-rotated
            # view-square affine over ``obs.ortho_view_corners_xy``.
            if obs.ortho_view_corners_xy is not None:
                projected = project_mask_to_world_ortho(
                    full,
                    depth=obs.depth,
                    altitude_m=obs.altitude_m,
                    view_corners_xy=obs.ortho_view_corners_xy,
                    return_xy_cloud=True,
                    return_xyz_cloud=True,
                    tile=obs.tile,
                )
            else:
                projected = None
            if projected is None:
                continue
            world_xy = projected.world_xy
            n_valid_pixels = projected.n_valid_pixels
            world_xy_cloud = projected.world_xy_cloud
            world_xyz_cloud = projected.world_xyz_cloud
            tile_cells = projected.tile_cells
            voxel_set: np.ndarray | None = None
            voxel_z_range: tuple[float, float] | None = None
            if world_xyz_cloud is not None and obs.tile is not None:
                voxel_set, voxel_z_range = voxelize_world_cloud(
                    world_xyz_cloud, obs.tile
                )

            attrs: dict[str, str] = {}

            obj_id = int(det["object_id"])
            label = str(det["label"])
            score = float(det["score"])
            if source_tier == "sam3_1_image":
                track_id = f"sam3_1_img_{det_idx}"
            else:
                track_id = f"sam3_1_{obj_id}"
            metadata: dict[str, object] = {
                "concept": label,
                "sam3_1_object_id": obj_id,
                "sam3_1_score": score,
                "track_id": track_id,
                "pixel_bbox": [int(r0), int(c0), int(r1), int(c1)],
                "pixel_area": area,
                "world_xy_cloud": world_xy_cloud,
                "mask_pixel_count": int(n_valid_pixels),
                "model_id": self.model_id,
                "frame_index": frame_index,
            }
            if tile_cells is not None and tile_cells.size:
                metadata["tile_cells"] = tile_cells.astype(np.int32, copy=False)
            if voxel_set is not None and voxel_set.shape[0] > 0:
                metadata["voxel_set"] = voxel_set
                metadata["voxel_z_range"] = voxel_z_range
            out.append(
                DetectedObject(
                    world_xy=world_xy,
                    label=label,
                    confidence=score,
                    class_hint=resolve_class_hint(label),
                    source_tier=source_tier,
                    metadata=metadata,
                    attributes=attrs,
                    pixel_mask=full,
                    pixel_bbox=(int(r0), int(c0), int(r1), int(c1)),
                )
            )
            if len(out) >= self.max_per_step:
                break
        return out
