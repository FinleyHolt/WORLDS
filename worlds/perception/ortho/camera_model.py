"""The hole-free top-down ortho the nadir observation crops.

Built from a block's co-registered 0.1 m/px RGB PNG + height GeoTIFF
(``bake_ortho_from_rasters``) and published as a memory-mapped cache beside
the rasters (``load_ortho_or_rasters``), so every process on a node maps one
copy.

The ortho is the single hole-free 2D source of truth: interior holes (cells
enclosed by coverage — photogrammetry gaps under canopy) are filled by
``ortho_fill.fill_ortho_holes``, while boundary no-data (the block's exterior
frame, water, scan edges) keeps ``alpha=0`` so no fill projects to a frame
edge. Runtime nadir perception crops directly over this ortho
(``observation.crop_ortho_observation``).

World frame convention (matches ``perception/observation.py``):
    x = east, y = north, z = up (meters).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# The rasters opened here are our own baked orthos, not untrusted uploads;
# a whole-AOI map (~460 MP for a city at 0.3 m/px) exceeds PIL's
# decompression-bomb ceiling (~178 MP), so lift it deliberately.
try:
    from PIL import Image as _pil_image

    _pil_image.MAX_IMAGE_PIXELS = None
except ImportError:  # pragma: no cover - PIL is a hard dep in practice
    pass


def _res_tag(m_per_px: float) -> str:
    return f"{m_per_px:.3f}".rstrip("0").rstrip(".")


def _mmap_dir(rgbd_dir, map_name: str, m_per_px: float) -> Path:
    """Where the MAPPABLE copy of a raster bake lives.

    Beside the rasters it was built from, so whatever process needs it finds
    it with no second path to configure, and pointing at different rasters
    invalidates it by construction.
    """
    return Path(rgbd_dir) / "ortho" / f"{map_name}_m{_res_tag(m_per_px)}.mmap"


# The three arrays that carry the pixels. Everything else in the bake dict is
# a scalar and rides in ``meta.json`` beside them.
_MMAP_ARRAYS = ("rgb", "height", "alpha")


def _read_ortho_mmap(d: Path, m_per_px: float) -> dict | None:
    """The bake, memory-mapped. ``None`` when the cache is absent or partial.

    ``mmap_mode="r"`` is the point twice over. The arrays never enter this
    process's heap, so N bench workers on one node share ONE page-cache copy
    of a ~3.6 GB map instead of holding N of them; and the load is a few
    ``mmap`` calls instead of a decode.
    """
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        bake: dict = {
            k: np.load(d / f"{k}.npy", mmap_mode="r") for k in _MMAP_ARRAYS
        }
    except (OSError, ValueError, KeyError):
        return None
    bake.update(
        x_min=float(meta["x_min"]),
        y_min=float(meta["y_min"]),
        px_per_m=float(meta["px_per_m"]),
        m_per_px=float(m_per_px),
    )
    return bake


def _write_ortho_mmap(d: Path, bake: dict) -> None:
    """Publish ``bake`` so the next process maps it instead of building it.

    Written to a sibling temp dir and RENAMED. The readers are other bench
    workers starting at the same moment, and a half-written ``rgb.npy`` sitting
    at its final path is a torn ortho every one of them would map and trust.
    Rename is atomic: a reader sees the whole cache or no cache.

    A REBUILD HAS TO WIN. ``os.replace`` refuses a non-empty directory, so
    renaming onto a cache that already exists fails and leaves the stale one
    serving -- an ortho outliving the rasters it was built from, which is the
    one way this cache could be wrong rather than merely slow. The old cache is
    moved aside first. A reader arriving in the gap between the two renames
    sees no cache and builds, which is correct and only costs it the build.

    Best-effort. A read-only or full filesystem costs the build again, never
    the run.
    """
    tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
    old = d.with_name(f"{d.name}.old{os.getpid()}")
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        for k in _MMAP_ARRAYS:
            np.save(tmp / f"{k}.npy", np.ascontiguousarray(bake[k]))
        (tmp / "meta.json").write_text(
            json.dumps({k: float(bake[k])
                        for k in ("x_min", "y_min", "px_per_m")})
        )
        if d.exists():
            os.replace(d, old)
        os.replace(tmp, d)
    except OSError as exc:
        log.warning("ortho mmap cache write failed at %s: %s", d, exc)
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        shutil.rmtree(old, ignore_errors=True)


# A flight crops one map, so two entries cover it. Entry size scales with the
# map: rgb u8 + height f32 + alpha u8 runs ~130 MB for a SensatUrban block.
_ORTHO_CACHE_MAX_ENTRIES = 2


def bake_ortho_from_rasters(
    rgbd_dir,
    map_name: str,
    *,
    m_per_px: float = 0.10,
    fill: bool = True,
) -> dict:
    """Build the canonical ortho dict from a co-registered 0.1 m/px RGB PNG +
    height GeoTIFF (``<map>.png`` + ``<map>.tif`` under ``rgbd_dir``).

    Output contract ``{rgb, height, alpha, x_min, y_min, px_per_m}`` in the
    world frame (x=east, y=north; row 0 = y_max). The GeoTIFF affine supplies
    the world extent, so it co-registers with ``GROUND_LEVEL``/view-square
    geometry exactly as the vendored cropclient did.
    """
    import rasterio  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    rgbd_dir = Path(rgbd_dir)
    rgb = np.asarray(Image.open(rgbd_dir / f"{map_name}.png").convert("RGB"), dtype=np.uint8)
    with rasterio.open(rgbd_dir / f"{map_name}.tif") as src:
        height = np.asarray(src.read(1), dtype=np.float32)
        b = src.bounds
        px_per_m = 1.0 / abs(float(src.transform.a))
        x_min, y_min = float(b.left), float(b.bottom)
    if rgb.shape[:2] != height.shape:
        height = np.asarray(
            Image.fromarray(height).resize(
                (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )
    # Upstream nodata is literal 0 RGB; coverage = any nonzero channel.
    alpha = (rgb.max(axis=2) > 0).astype(np.uint8) * 255
    if fill:
        from worlds.perception.ortho.ortho_fill import fill_ortho_holes  # noqa: PLC0415

        rgb, height, alpha = fill_ortho_holes(rgb, height, alpha)
        height = height.copy()
        height[alpha == 0] = 0.0  # boundary no-data: sentinel-clear height
    return {
        "rgb": rgb,
        "height": height,
        "alpha": alpha,
        "x_min": x_min,
        "y_min": y_min,
        "px_per_m": float(px_per_m),
        "m_per_px": float(m_per_px),
    }


_ORTHO_RASTER_CACHE: dict[tuple, dict] = {}
_ORTHO_RASTER_BUILD_LOCK = threading.Lock()


def load_ortho_or_rasters(
    map_name: str,
    *,
    rgbd_dir=None,
    m_per_px: float = 0.10,
) -> dict | None:
    """Return the canonical filled ortho dict for ``map_name``: the mapped
    cache beside the rasters if one is published, else built + filled from the
    0.1 m/px rasters. This is the ONE 2D source-of-truth loader the
    observation crops from. Cached (LRU) so repeated crops of a block are
    cheap.
    """
    if rgbd_dir is None:
        return None
    key = (str(map_name), str(rgbd_dir), float(m_per_px))
    cached = _ORTHO_RASTER_CACHE.get(key)
    if cached is not None:
        return cached
    # Serialize the miss path per process. Two threads that reach here on a
    # cold cache unlocked both build and both write the SAME PID-keyed tmp dir
    # in _write_ortho_mmap: one thread's os.replace(tmp, d) pulls the dir out
    # from under the other's np.save, and a reader's mmap outlives a writer's
    # rmtree -- a SIGSEGV that killed the station mid-flight. Under the lock the
    # first builds and publishes; the waiter re-reads the cache and maps it.
    with _ORTHO_RASTER_BUILD_LOCK:
        cached = _ORTHO_RASTER_CACHE.get(key)
        if cached is not None:
            return cached
        # MAP IT IF SOMEONE ALREADY BUILT IT. Building this from rasters is ~20 s
        # for a ~460 MP city-wide map and every process pays it: measured on a
        # 48-worker arm, 47 cold builds cost 936 s, more than the 435 warm stops
        # in the same window put together. The result is a pure function of the
        # rasters, so the first process to build it publishes it and the rest map
        # it -- which also collapses N heap copies of a ~3.6 GB map into one
        # page-cache copy the whole node shares.
        mm = _mmap_dir(rgbd_dir, map_name, m_per_px)
        bake = _read_ortho_mmap(mm, m_per_px)
        if bake is None:
            bake = bake_ortho_from_rasters(
                rgbd_dir, map_name, m_per_px=m_per_px, fill=True
            )
            _write_ortho_mmap(mm, bake)
        if len(_ORTHO_RASTER_CACHE) >= _ORTHO_CACHE_MAX_ENTRIES:
            _ORTHO_RASTER_CACHE.pop(next(iter(_ORTHO_RASTER_CACHE)))
        _ORTHO_RASTER_CACHE[key] = bake
        return bake
