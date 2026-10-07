"""SAM 3.1 image adapter: the client of a segmentation server's ``/segment``.

Each SAHI tile of a frame is POSTed with the episode's concept list; the
server segments every concept in one forward and returns bbox-cropped,
bit-packed masks (:mod:`worlds.util.mask_codec`), which the client splits,
projects to world coordinates and colours locally. Cross-frame identity is
the world-space tracker's. ``SAM_SERVER_URL`` names the endpoint, or a
comma-separated list of replicas.
"""

from __future__ import annotations

import base64
import functools
import itertools
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from worlds.llm.http import TRANSIENT_CLIENT_STATUSES
from worlds.perception.detection import DetectedObject
from worlds.perception.class_hint import resolve_class_hint
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.perception.geolocate import (
    project_mask_to_world_ortho,
    voxelize_world_cloud,
)
from worlds.perception.observation import Observation
from worlds.util.mask_codec import decode_mask_full
from worlds.util.mask_region import MaskRegion, mask_extent

log = logging.getLogger(__name__)

DEFAULT_SAM_SERVER_URL = "http://127.0.0.1:8772"

# SAM 3.1's encoder input size; the client letterboxes to it so the server
# sees identical pixels for a fraction of the wire bytes.
_SAM_INPUT_SIZE = 1008


class SamServerOutage(RuntimeError):
    """Every tile of a detect call got no usable ``/segment`` response after
    retries (a 200 with zero detections is an empty frame, not an outage).
    ``errors.is_infra_fault`` classes it as infrastructure: the episode is
    re-queued, not scored.
    """


class SamRequestRefused(RuntimeError):
    """The segmenter refused the request this client built (a 4xx other than
    408 or 429): the method's own failure, raised at once, so the episode
    lands ``crashed`` (scored)."""


def sam_endpoints() -> list[str]:
    """``SAM_SERVER_URL`` as a list of replica base URLs (the default when
    unset); a set but blank value raises ``ValueError``."""
    raw = os.environ.get("SAM_SERVER_URL", DEFAULT_SAM_SERVER_URL)
    eps = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    if not eps:
        raise ValueError("SAM_SERVER_URL is empty")
    return eps


_rr = itertools.count()
# Per replica, in this process: the recent round trip (EWMA, seconds), how
# many of this process's calls it holds, and how many picks have passed it by.
_lat: dict[str, float] = {}
_busy: dict[str, int] = {}
_idle: dict[str, int] = {}
_pick_lock = threading.Lock()
# A replica passed over this many times is probed again: its estimate is stale
# once the calls that were queueing on it have moved on.
_PROBE_AFTER = 40


def _pick_url() -> str:
    """The replica with the least expected wait: its recent round trip times
    one more than this process's calls queued on it. A replica never tried,
    or passed over ``_PROBE_AFTER`` times, scores zero so it is measured
    again; ties rotate. (Round-robin would put a slow replica's queue on
    every SAHI stop, which waits for its slowest tile.)
    """
    eps = sam_endpoints()
    n = len(eps)
    with _pick_lock:
        off = next(_rr)

        def expected(i: int) -> tuple[float, int]:
            u = eps[i]
            if u not in _lat or _idle.get(u, 0) >= _PROBE_AFTER:
                score = 0.0
            else:
                score = _lat[u] * (_busy.get(u, 0) + 1)
            return score, (i - off) % n

        url = eps[min(range(n), key=expected)]
        for u in eps:
            _idle[u] = _idle.get(u, 0) + 1
        _idle[url] = 0
        _busy[url] = _busy.get(url, 0) + 1
    return url


def _release_url(url: str, seconds: float) -> None:
    """Book a finished (or failed) call's time into the replica's round-trip
    estimate and drop its in-flight count."""
    with _pick_lock:
        _busy[url] = max(0, _busy.get(url, 0) - 1)
        _lat[url] = seconds if url not in _lat else 0.7 * _lat[url] + 0.3 * seconds


def _post_segment_avoid_stale_pool(*, picker, json_body) -> dict | None:
    """POST ``/segment`` with no pooled socket ever reused: a fresh
    single-slot ``requests.Session`` per call and ``Connection: close``.
    urllib3 retries POST on connect/read errors and 502/503/504; each of 3
    attempts picks a replica via ``picker()``. A 4xx other than 408 or 429
    raises :class:`SamRequestRefused`. Returns the JSON payload, or ``None``
    after the last attempt fails.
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
        base = picker()
        url = base + "/segment"
        t0 = time.perf_counter()
        try:
            with requests.Session() as s:
                adapter = HTTPAdapter(
                    max_retries=retry, pool_connections=1, pool_maxsize=1
                )
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                resp = s.post(url, json=json_body, headers=headers, timeout=120)
                if (
                    400 <= resp.status_code < 500
                    and resp.status_code not in TRANSIENT_CLIENT_STATUSES
                ):
                    raise SamRequestRefused(
                        f"/segment refused the request: HTTP {resp.status_code} at {url}: "
                        f"{resp.text[:200]}"
                    )
                resp.raise_for_status()
                return resp.json()
        except requests.exceptions.RequestException as e:
            last_exc = e
        finally:
            _release_url(base, time.perf_counter() - t0)
        if attempt < 2:
            time.sleep(0.5 * (attempt + 1))
    log.warning(
        "/segment call failed after 3 attempts (stale-pool avoidance active): %s",
        last_exc,
    )
    return None


# Nearest-name colour anchors for a detection's perceived colour (the
# segmenter is asked for bare nouns; colour is read here, off the pixels).
# White, black, gray, red and blue are the median perceived (mask-interior)
# RGB of labelled cars on the CityNav rasters; the ideal sRGB anchors are too
# bright for these dark frames. The rest keep their ideal sRGB value. Silver
# has no anchor: its ideal value sits above the calibrated white here and
# would capture most white cars.
_COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "white": (175, 183, 191), "black": (77, 86, 98), "gray": (121, 132, 145),
    "red": (135, 78, 88), "blue": (75, 101, 136), "green": (45, 130, 70),
    "yellow": (215, 205, 70), "orange": (220, 130, 45), "brown": (110, 75, 50),
    "tan": (200, 180, 145), "gold": (200, 165, 70),
}


# Colour is read over the mask's interior: a small car mask's boundary pixels
# straddle the road and drag the median darker and greyer.
_COLOR_INTERIOR_PCTL = 50
_COLOR_INTERIOR_MIN_PX = 12


def _interior_mask(region) -> "np.ndarray":
    """The crop-local selection of the region's inner pixels (distance from
    edge at or above the ``_COLOR_INTERIOR_PCTL`` percentile); the full mask
    when that would leave too few pixels."""
    from scipy import ndimage

    m_box = region.crop
    if int(m_box.sum()) < _COLOR_INTERIOR_MIN_PX:
        return m_box
    sub = np.pad(m_box, 1)  # 1px False border so the boundary registers
    d = ndimage.distance_transform_edt(sub)
    if d.max() <= 1.0:
        return m_box
    inner_sub = (d >= np.percentile(d[sub], _COLOR_INTERIOR_PCTL)) & sub
    inner_box = inner_sub[1:-1, 1:-1]
    return inner_box if int(inner_box.sum()) >= _COLOR_INTERIOR_MIN_PX else m_box


# Per-colour reliability prior on the colour confidence (seed values, not
# fitted): chromatic colours read unreliably off dark nadir masks,
# achromatic ones reliably.
_COLOR_RELIABILITY_PRIOR_DEFAULT = 0.35  # chromatic seed
_COLOR_ACHROMATIC = frozenset({"white", "black", "gray", "silver"})


def _color_reliability_prior(name: str) -> float:
    return 0.82 if name in _COLOR_ACHROMATIC else _COLOR_RELIABILITY_PRIOR_DEFAULT


def _dominant_color(rgb: np.ndarray, region: MaskRegion):
    """Nearest-palette ``(name, conf)`` of the median colour over the mask's
    interior, or None on a shape-mismatched or empty input."""
    if not isinstance(region, MaskRegion):
        raise TypeError(
            f"_dominant_color takes a MaskRegion, got {type(region).__name__}"
        )
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or tuple(rgb.shape[:2]) != tuple(region.frame_shape):
        return None
    inner_box = _interior_mask(region)
    if not inner_box.any():
        return None
    px = region.window(rgb)[inner_box][:, :3].astype(np.float32)
    if px.shape[0] == 0:
        return None
    med = np.median(px, axis=0)
    dists = sorted(
        (float(np.sum((med - np.asarray(anchor, dtype=np.float32)) ** 2)), cname)
        for cname, anchor in _COLOR_PALETTE.items()
    )
    name = dists[0][1]
    # Confidence: the margin in [0, 1] between the nearest and runner-up
    # anchor distances, times the colour's reliability prior.
    d1 = float(np.sqrt(max(0.0, dists[0][0])))
    d2 = float(np.sqrt(max(0.0, dists[1][0]))) if len(dists) > 1 else d1
    margin = (d2 - d1) / (d2 + d1) if (d1 + d2) > 0.0 else 0.0
    conf = round(max(0.0, min(1.0, margin * _color_reliability_prior(name))), 3)
    return name, conf


def _set_color_attr(attrs: dict, rgb, region) -> None:
    """Populate ``attrs['color']`` (coarse name) and ``attrs['color_conf']``
    from the region's pixels, if derivable. No-op on a degenerate input."""
    col = _dominant_color(rgb, region)
    if col is not None:
        attrs["color"] = col[0]
        attrs["color_conf"] = f"{col[1]:.3f}"


# Per-instance mask split. SAM 3 emits one mask per query with no instance
# separation (arXiv:2511.16719 §3), so a mask can span disjoint objects or
# carry speckle; each mask is split into connected components. The speckle
# floor is a fraction of the class's median clean-mask area in the frame.
_INSTANCE_SPLIT_AREA_FRAC = 0.10
_INSTANCE_SPLIT_MIN_REF_SAMPLES = 5
# A non-largest component more than this fraction covered by another
# same-class detection's primary is dropped as a redundant partial.
_INSTANCE_SPLIT_REDUNDANT_FRAC = 0.5


def _connected_components(region: MaskRegion) -> "list[MaskRegion]":
    """8-connected components of a region in raster order, each re-boxed to
    its own extent; ``[region]`` itself when there is one."""
    from scipy import ndimage

    labels, n = ndimage.label(region.crop, structure=np.ones((3, 3), dtype=bool))
    if n <= 1:
        return [region]
    return [region.with_crop(labels == i).tightened() for i in range(1, n + 1)]


def split_into_instances(
    region: MaskRegion,
    *,
    ref_area_px: float | None = None,
    min_area_px: int = 16,
    coverage_count: "np.ndarray | None" = None,
) -> "list[MaskRegion]":
    """Split a SAM concept mask into per-instance connected-component masks.

    A single-component mask is returned unchanged. Otherwise the largest
    component (the primary) is always kept, and each other one is dropped as
    speckle (area below ``max(min_area_px, _INSTANCE_SPLIT_AREA_FRAC *
    ref_area_px)``) or as redundant (over ``_INSTANCE_SPLIT_REDUNDANT_FRAC``
    of it under ``coverage_count``, the per-pixel count of same-class
    primaries), else kept. Keying redundancy off primaries, not raw overlap,
    keeps a small object that is only ever covered by merged masks.
    """
    comps = _connected_components(region)
    if len(comps) <= 1:
        return comps
    floor = int(min_area_px)
    if ref_area_px is not None and ref_area_px > 0:
        floor = max(floor, int(round(_INSTANCE_SPLIT_AREA_FRAC * float(ref_area_px))))
    order = sorted(comps, key=lambda c: c.area, reverse=True)
    cov = None if coverage_count is None else np.asarray(coverage_count)
    kept = [order[0]]  # largest = the detection's primary instance, always kept
    for c in order[1:]:
        if c.area < floor:
            continue  # speckle
        # Components are disjoint, so any coverage is another detection's primary.
        if cov is not None and float((c.window(cov)[c.crop] >= 1).mean()) > _INSTANCE_SPLIT_REDUNDANT_FRAC:
            continue  # redundant sliver of an already-detected neighbor
        kept.append(c)
    return kept


# zlib level of the lossless wire PNG: level 1 encodes a 1008 tile in 79 ms
# against 259 ms at level 6, for 0.4% more bytes. JPEG is not used: SAM is
# bit-deterministic on a PNG, and JPEG q95 moves 12% of detections.
_PNG_WIRE_LEVEL = 1


def _png_wire_bytes(canvas: np.ndarray) -> bytes:
    """Encode a letterboxed RGB frame as a PNG for the ``/segment`` wire (cv2,
    SUB filter). cv2 writes BGR and the server decodes RGB, hence the channel
    reversal (``test_wire_png_is_lossless`` decodes through PIL).
    """
    import cv2

    ok, buf = cv2.imencode(
        ".png",
        canvas[:, :, ::-1],
        [
            cv2.IMWRITE_PNG_COMPRESSION,
            _PNG_WIRE_LEVEL,
            cv2.IMWRITE_PNG_FILTER,
            cv2.IMWRITE_PNG_FILTER_SUB,
        ],
    )
    if not ok:
        raise RuntimeError("cv2 refused to PNG-encode the SAM wire frame")
    return buf.tobytes()


def _letterbox_to_sam(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Aspect-preserving resize + center-pad to ``_SAM_INPUT_SIZE``; returns
    ``(canvas, scale, pad_top, pad_left)`` with ``new = scale*orig + pad``.
    A frame already at the input size passes through 1:1.
    """
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return (
            np.zeros((_SAM_INPUT_SIZE, _SAM_INPUT_SIZE, 3), dtype=np.uint8),
            1.0,
            0,
            0,
        )
    if h == w == _SAM_INPUT_SIZE:
        return np.ascontiguousarray(rgb, dtype=np.uint8), 1.0, 0, 0
    scale = float(_SAM_INPUT_SIZE) / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray(rgb.astype(np.uint8)).resize(
            # LANCZOS both ways: Pillow scales its support, so a shrink is anti-aliased.
            (new_w, new_h), resample=Image.Resampling.LANCZOS
        )
    )
    canvas = np.zeros((_SAM_INPUT_SIZE, _SAM_INPUT_SIZE, 3), dtype=np.uint8)
    pad_top = (_SAM_INPUT_SIZE - new_h) // 2
    pad_left = (_SAM_INPUT_SIZE - new_w) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, scale, pad_top, pad_left


#: Threads that label, project and colour one frame's masks; the output
#: order is the serial loop's at any width.
_DECODE_WORKERS = 4


@dataclass
class SamDetectClient:
    """Client of the SAM 3.1 image server: :meth:`detect` POSTs ``/segment``
    once per SAHI tile with the full concept union (one encoder forward
    serves every concept)."""

    concept_provider: ReasonerUnionConceptProvider
    score_threshold: float = 0.3
    min_area_px: int = 16
    max_per_step: int = 64
    # SAHI: 1008 px tiles fed to SAM 1:1, merged by cross-tile IoU-NMS; with
    # rgb_upscale_px 2016 a frame is 3x3 tiles at the ortho's native detail.
    sahi_overlap: float = 0.2
    sahi_nms_iou: float = 0.5
    # Tiles with no usable response over this client's life (one episode;
    # the row's ``sam_tiles_failed``).
    sahi_tiles_failed: int = field(default=0, init=False)
    _failed_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @staticmethod
    def _tile_bounds(
        H: int, W: int, overlap: float
    ) -> "list[tuple[int, int, int, int]]":
        """``(r0, r1, c0, c1)`` tiles of exactly ``_SAM_INPUT_SIZE``, their count
        derived from the frame size and overlap (2016 px gives starts {0, 504,
        1008})."""
        t = _SAM_INPUT_SIZE

        def starts(size: int) -> "list[int]":
            if size <= t:
                return [0]
            step = max(1, int(round(t * (1.0 - overlap))))
            n = max(2, -(-(size - t) // step) + 1)  # ceil((size-t)/step) + 1
            return [int(round(i * (size - t) / (n - 1))) for i in range(n)]

        rs = starts(H)
        cs = starts(W)
        return [(r, min(r + t, H), c, min(c + t, W)) for r in rs for c in cs]

    @staticmethod
    def _nms_masks(
        items: "list[tuple[np.ndarray | None, tuple[int, int, int, int], int, str, float]]",
        iou_thr: float,
    ) -> "list[tuple[np.ndarray, tuple[int, int, int, int], str, float]]":
        """Greedy cross-tile IoU-NMS (highest score wins) over
        ``(crop, bbox_rcrc, area, label, score)`` items, full-frame bboxes,
        pixel work on bbox intersections only. ``None`` crops are dropped."""
        order = sorted(range(len(items)), key=lambda i: -items[i][4])
        kept: list[tuple] = []  # (crop, (r0,c0,r1,c1), area, label, score)
        for i in order:
            crop, bb, a, lab, sc = items[i]
            if crop is None:
                continue
            dup = False
            for kcrop, kbb, ka, _, _ in kept:
                if bb[2] < kbb[0] or bb[0] > kbb[2] or bb[3] < kbb[1] or bb[1] > kbb[3]:
                    continue  # bboxes disjoint -> no overlap
                wr0, wr1 = max(bb[0], kbb[0]), min(bb[2], kbb[2])
                wc0, wc1 = max(bb[1], kbb[1]), min(bb[3], kbb[3])
                inter = int(
                    (
                        crop[
                            wr0 - bb[0] : wr1 - bb[0] + 1,
                            wc0 - bb[1] : wc1 - bb[1] + 1,
                        ]
                        & kcrop[
                            wr0 - kbb[0] : wr1 - kbb[0] + 1,
                            wc0 - kbb[1] : wc1 - kbb[1] + 1,
                        ]
                    ).sum()
                )
                if inter and inter / (a + ka - inter) > iou_thr:
                    dup = True
                    break
            if not dup:
                kept.append((crop, bb, a, lab, sc))
        return [(crop, bb, lab, sc) for (crop, bb, _a, lab, sc) in kept]

    def detect(self, obs: Observation) -> list[DetectedObject]:
        """Detect the provider's concepts in ``obs``: segment each SAHI tile,
        merge by cross-tile NMS, then split, project and colour the kept
        masks. Raises :class:`SamServerOutage` when every tile failed."""
        concepts = list(self.concept_provider.concepts_for())
        if not concepts:
            return []
        rgb = obs.rgb
        H, W = int(rgb.shape[0]), int(rgb.shape[1])
        # (crop, bbox_rcrc, area, label, score); crop None = empty mask
        tiledets: list[tuple] = []
        n_failed = 0
        bounds = self._tile_bounds(H, W, self.sahi_overlap)

        # One thread per tile; ex.map keeps bounds order, which NMS
        # tie-breaking depends on.
        with ThreadPoolExecutor(
            max_workers=len(bounds), thread_name_prefix="sahi-tile"
        ) as ex:
            per_tile = list(ex.map(functools.partial(self._segment_tile, rgb, concepts), bounds))
        for tile_out in per_tile:
            if tile_out is None:
                n_failed += 1
            else:
                tiledets.extend(tile_out)
        if n_failed:
            with self._failed_lock:
                self.sahi_tiles_failed += n_failed
        if bounds and n_failed == len(bounds):
            # A partial failure only warns below and keeps the other tiles.
            raise SamServerOutage(
                f"SAM SAHI outage: all {len(bounds)} tiles failed "
                "(/segment returned no usable response after retries) — "
                "whole-frame outage, not a partial or empty frame"
            )
        kept = [
            (MaskRegion(crop, bb, (H, W)), label, score)
            for crop, bb, label, score in self._nms_masks(tiledets, self.sahi_nms_iou)
        ]
        if n_failed:
            log.warning(
                "%d/%d SAHI tiles failed (/segment returned no usable response "
                "after retries): this frame is partial-blind, its recall degraded "
                "over those tiles, not a clean empty",
                n_failed,
                len(bounds),
            )
        log.info(
            "SAHI native: %d tiles, %d failed (%d tile-dets -> %d after NMS)",
            len(bounds),
            n_failed,
            len(tiledets),
            len(kept),
        )
        return self._decode_to_detections(kept, obs=obs)

    def _segment_tile(
        self, rgb: np.ndarray, concepts: list[str], bound: tuple[int, int, int, int]
    ) -> list[tuple] | None:
        """One tile's tiledets in wire order, or None when ``/segment`` gave no
        usable response. Reads only shared-immutable state, so tiles run
        concurrently."""
        r0, r1, c0, c1 = bound
        sub = rgb[r0:r1, c0:c1]
        ch, cw = int(sub.shape[0]), int(sub.shape[1])
        canvas, scale, pad_top, pad_left = _letterbox_to_sam(sub)
        json_body = {
            "image_b64": base64.b64encode(_png_wire_bytes(canvas)).decode("ascii"),
            "concepts": concepts,
            "score_threshold": float(self.score_threshold),
            "min_area_px": int(self.min_area_px),
            "max_per_image": int(self.max_per_step),
            "resolution": _SAM_INPUT_SIZE,
        }
        payload = _post_segment_avoid_stale_pool(
            picker=_pick_url, json_body=json_body
        )
        if payload is None:
            # A failure, not "no detections": the caller counts it.
            return None
        wire_H, wire_W = payload.get(
            "image_shape_hw", [_SAM_INPUT_SIZE, _SAM_INPUT_SIZE]
        )
        new_h = max(1, int(round(ch * scale)))
        new_w = max(1, int(round(cw * scale)))
        # A native tile needs no inverse resize.
        native = (
            scale == 1.0
            and pad_top == 0
            and pad_left == 0
            and (new_h, new_w) == (ch, cw)
        )
        tile_out: list[tuple] = []
        for det in payload.get("detections", []):
            wire = decode_mask_full(det, (wire_H, wire_W))
            inner = wire[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            if native:
                tile_full = inner
            else:
                tile_full = (
                    np.asarray(
                        Image.fromarray(inner.astype(np.uint8) * 255).resize(
                            (cw, ch), resample=Image.Resampling.NEAREST
                        )
                    )
                    > 0
                )
            area = int(tile_full.sum())
            if area < self.min_area_px:
                continue
            lab, sc = str(det["label"]), float(det["score"])
            extent = mask_extent(tile_full)
            if extent is None:
                # zero-pixel mask (min_area_px == 0): counted as a
                # tile-det, dropped by NMS like any empty mask.
                tile_out.append((None, (0, 0, 0, 0), 0, lab, sc))
                continue
            lr0, lc0, lr1, lc1 = extent
            # .copy() releases the decoded wire-frame array the slice views
            crop = tile_full[lr0 : lr1 + 1, lc0 : lc1 + 1].copy()
            tile_out.append(
                (crop, (r0 + lr0, c0 + lc0, r0 + lr1, c0 + lc1), area, lab, sc)
            )
        return tile_out

    def _decode_to_detections(
        self, kept: list[tuple[MaskRegion, str, float]], *, obs: Observation
    ) -> list[DetectedObject]:
        """Turn the merged ``(region, label, score)`` masks into
        ``DetectedObject``s: :meth:`_decode_pass` gathers per-class split
        statistics, :meth:`_split_and_pack` splits and packs each mask, and
        :meth:`_emit_under_cap` replays the packs in order under ``max_per_step``.
        """
        n_workers = max(1, min(_DECODE_WORKERS, len(kept) or 1))
        class_ref, coverage_by_label = self._decode_pass(kept, n_workers=n_workers)
        split_and_pack = functools.partial(
            self._split_and_pack,
            obs=obs,
            class_ref=class_ref,
            coverage_by_label=coverage_by_label,
        )
        with ThreadPoolExecutor(
            max_workers=n_workers, thread_name_prefix="sam-pack"
        ) as ex:
            pass2 = list(ex.map(split_and_pack, kept))
        return self._emit_under_cap(pass2, n_decoded=len(kept))

    def _decode_pass(
        self, kept: list[tuple[MaskRegion, str, float]], *, n_workers: int
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Per class: the median clean single-component area (``class_ref``,
        the speckle floor) and the per-pixel count of primaries
        (``coverage_by_label``, the redundancy check). Labelling runs
        concurrently; accumulation runs here in mask order."""
        class_ref_areas: dict[str, list[int]] = {}
        coverage_by_label: dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(
            max_workers=n_workers, thread_name_prefix="sam-decode"
        ) as ex:
            pass1 = list(ex.map(lambda item: _connected_components(item[0]), kept))
        for (region, label, _score), comps in zip(kept, pass1):
            primary = comps[0] if len(comps) == 1 else max(comps, key=lambda c: c.area)
            cov = coverage_by_label.get(label)
            if cov is None:
                cov = np.zeros(region.frame_shape, dtype=np.int16)
                coverage_by_label[label] = cov
            primary.window(cov)[primary.crop] += 1
            if len(comps) == 1:
                class_ref_areas.setdefault(label, []).append(region.area)
        class_ref: dict[str, float] = {
            lab: float(np.median(areas))
            for lab, areas in class_ref_areas.items()
            if len(areas) >= _INSTANCE_SPLIT_MIN_REF_SAMPLES
        }
        return class_ref, coverage_by_label

    def _pack(self, region, score, label, *, obs: Observation):
        """Project, colour and pack one region into a DetectedObject, or None
        when too few of its pixels have valid depth."""
        projected = project_mask_to_world_ortho(
            region,
            depth=obs.depth,
            altitude_m=obs.altitude_m,
            view_corners_xy=obs.ortho_view_corners_xy,
            tile=obs.tile,
        )
        if projected is None:
            return None
        attrs: dict[str, str] = {}
        _set_color_attr(attrs, obs.rgb, region)
        metadata: dict[str, object] = {}
        if projected.tile_cells is not None:
            metadata["tile_cells"] = projected.tile_cells
        # For the 3D track matcher (``sws.graph.runtime_match``).
        voxels, z_range = voxelize_world_cloud(projected.world_xyz_cloud, obs.tile)
        metadata["voxel_set"] = voxels
        metadata["voxel_z_range"] = z_range
        return DetectedObject(
            world_xy=projected.world_xy,
            label=label,
            confidence=score,
            class_hint=resolve_class_hint(label),
            source_tier="sam3_1_image",
            metadata=metadata,
            attributes=attrs,
            mask=region,
        )

    def _split_and_pack(
        self,
        item: tuple[MaskRegion, str, float],
        *,
        obs: Observation,
        class_ref: dict[str, float],
        coverage_by_label: dict[str, np.ndarray],
    ):
        """Split one mask and pack each kept component. Returns ``(packs,
        fallback)``: the packed components, and the whole mask packed when
        none of them projected (else None)."""
        region, label, score = item
        components = split_into_instances(
            region,
            ref_area_px=class_ref.get(label),
            min_area_px=self.min_area_px,
            coverage_count=coverage_by_label.get(label),
        )
        packs = []
        for comp in components:
            d = self._pack(comp, score, label, obs=obs)
            if d is not None:
                packs.append(d)
        fallback = (
            self._pack(region, score, label, obs=obs)
            if not packs
            else None
        )
        return packs, fallback

    def _emit_under_cap(self, pass2: list, *, n_decoded: int) -> list[DetectedObject]:
        """Emit the packs in mask order (a mask with no packs emits its
        fallback), stopping at ``max_per_step``."""
        out: list[DetectedObject] = []
        hit_cap = False
        n_union_fallback = 0
        n_lost = 0
        for packs, fallback in pass2:
            emitted = 0
            for d in packs:
                out.append(d)
                emitted += 1
                if len(out) >= self.max_per_step:
                    hit_cap = True
                    break
            if emitted == 0 and not hit_cap:
                if fallback is not None:
                    out.append(fallback)
                    n_union_fallback += 1
                    if len(out) >= self.max_per_step:
                        hit_cap = True
                else:
                    n_lost += 1  # no valid depth anywhere
            if hit_cap:
                break
        if n_union_fallback or n_lost or hit_cap:
            log.warning(
                "split: %d masks -> %d dets; union_fallback=%d lost(no-depth)=%d "
                "cap_hit=%s max_per_step=%d",
                n_decoded,
                len(out),
                n_union_fallback,
                n_lost,
                hit_cap,
                self.max_per_step,
            )
        return out
