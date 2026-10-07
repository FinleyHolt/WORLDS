"""The hole-free top-down ortho the nadir observation crops.

Built from a block's co-registered 0.1 m/px RGB PNG + height GeoTIFF with
interior holes filled (``bake_ortho_from_rasters``), and published as a
memory-mapped cache beside the rasters (``load_ortho_or_rasters``) so every
process on a node maps one copy; the cache is rebuilt when the rasters or
this code change. World frame: x = east, y = north, z = up (metres).
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import logging
import os
import shutil
import threading
from pathlib import Path

import numpy as np
from PIL import Image as _pil_image

log = logging.getLogger(__name__)

# Our own rasters can exceed PIL's decompression-bomb ceiling (~178 MP).
_pil_image.MAX_IMAGE_PIXELS = None


#: The upstream rasters' resolution, which the ortho keeps; it names the
#: cache directory (:func:`_mmap_dir`).
M_PER_PX: float = 0.10


def _mmap_dir(rgbd_dir, map_name: str) -> Path:
    """Where the mappable copy of a raster bake lives: beside its rasters."""
    return Path(rgbd_dir) / "ortho" / f"{map_name}_m{M_PER_PX:g}.mmap"


@functools.lru_cache(maxsize=1)
def _bake_code_sha256() -> str:
    """sha256 of the code that builds the ortho (this module and the hole
    fill), so a cache built by other code is rebuilt."""
    from worlds.perception.ortho import ortho_fill

    digest = hashlib.sha256()
    for path in (__file__, ortho_fill.__file__):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _source_stamp(rgbd_dir, map_name: str) -> dict:
    """What the published cache must have been built from: each raster's
    byte size and mtime, and the building code's hash. A raster rewritten in
    place changes its mtime, so its stale cache is rebuilt."""
    rasters = {}
    for name in (f"{map_name}.png", f"{map_name}.tif"):
        st = (Path(rgbd_dir) / name).stat()
        rasters[name] = [int(st.st_size), int(st.st_mtime_ns)]
    return {"rasters": rasters, "code_sha256": _bake_code_sha256()}


# The pixel arrays; the bake's scalars ride in ``meta.json``.
_MMAP_ARRAYS = ("rgb", "height", "alpha")


def _read_ortho_mmap(d: Path, stamp: dict) -> dict | None:
    """The bake, memory-mapped (workers share one page-cache copy). ``None``
    when the cache is absent, partial, or not built from ``stamp``."""
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if meta.get("source") != stamp:
            return None
        bake: dict = {
            k: np.load(d / f"{k}.npy", mmap_mode="r") for k in _MMAP_ARRAYS
        }
    except (OSError, ValueError, KeyError):
        return None
    bake.update(
        x_min=float(meta["x_min"]),
        y_min=float(meta["y_min"]),
        px_per_m=float(meta["px_per_m"]),
    )
    return bake


def _write_ortho_mmap(d: Path, bake: dict, stamp: dict) -> None:
    """Publish ``bake`` atomically: written to a sibling temp dir and renamed,
    after moving any stale cache aside (``os.replace`` refuses a non-empty
    target). Best-effort: a write failure only costs the next process a build.
    """
    tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
    old = d.with_name(f"{d.name}.old{os.getpid()}")
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        for k in _MMAP_ARRAYS:
            np.save(tmp / f"{k}.npy", np.ascontiguousarray(bake[k]))
        meta = {k: float(bake[k]) for k in ("x_min", "y_min", "px_per_m")}
        (tmp / "meta.json").write_text(json.dumps({**meta, "source": stamp}))
        if d.exists():
            os.replace(d, old)
        os.replace(tmp, d)
    except OSError as exc:
        log.warning("ortho mmap cache write failed at %s: %s", d, exc)
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        shutil.rmtree(old, ignore_errors=True)


@contextlib.contextmanager
def _build_lock(d: Path):
    """Hold an exclusive cross-process lock on ``<d>.lock`` so one worker
    builds and the rest wait; without a lock file each process builds."""
    fd = None
    try:
        d.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(d.with_name(f"{d.name}.lock"), os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError as exc:
        log.warning("ortho build lock unavailable beside %s: %s", d, exc)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


# About 130 MB per SensatUrban block.
_ORTHO_CACHE_MAX_ENTRIES = 2


def bake_ortho_from_rasters(rgbd_dir, map_name: str) -> dict:
    """Build ``{rgb, height, alpha, x_min, y_min, px_per_m}`` (row 0 = y_max)
    from ``<map>.png`` + ``<map>.tif`` under ``rgbd_dir``; the GeoTIFF affine
    supplies the world extent."""
    import rasterio
    from PIL import Image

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
    from worlds.perception.ortho.ortho_fill import fill_ortho_holes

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
    }


_ORTHO_RASTER_CACHE: dict[tuple, dict] = {}
_ORTHO_RASTER_BUILD_LOCK = threading.Lock()


def load_ortho_or_rasters(
    map_name: str,
    *,
    rgbd_dir,
) -> dict:
    """The filled ortho dict for ``map_name``: the mapped cache when it
    matches :func:`_source_stamp`, else built and published. The last
    ``_ORTHO_CACHE_MAX_ENTRIES`` blocks stay cached in-process.
    """
    key = (str(map_name), str(rgbd_dir))
    cached = _ORTHO_RASTER_CACHE.get(key)
    if cached is not None:
        return cached
    # Serialised across threads (the tmp dir is PID-keyed) and, around a
    # build, across processes (_build_lock).
    with _ORTHO_RASTER_BUILD_LOCK:
        cached = _ORTHO_RASTER_CACHE.get(key)
        if cached is not None:
            return cached
        mm = _mmap_dir(rgbd_dir, map_name)
        stamp = _source_stamp(rgbd_dir, map_name)
        bake = _read_ortho_mmap(mm, stamp)
        if bake is None:
            with _build_lock(mm):
                bake = _read_ortho_mmap(mm, stamp)
                if bake is None:
                    bake = bake_ortho_from_rasters(rgbd_dir, map_name)
                    _write_ortho_mmap(mm, bake, stamp)
        if len(_ORTHO_RASTER_CACHE) >= _ORTHO_CACHE_MAX_ENTRIES:
            _ORTHO_RASTER_CACHE.pop(next(iter(_ORTHO_RASTER_CACHE)))
        _ORTHO_RASTER_CACHE[key] = bake
        return bake
