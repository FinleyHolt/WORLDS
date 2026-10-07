"""A detection mask as a crop plus where it sits in the frame.

Working on the crop keeps every stage's cost proportional to the object, not
the sensor. The crop and its box are validated together at construction, so a
stale box cannot silently narrow a scan. ``frame_shape`` rides along because
the ortho projectors normalise pixel coordinates by the frame extent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mask_extent(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """The inclusive ``(r0, c0, r1, c1)`` box of a 2-D bool mask's set
    pixels; ``None`` when none is set."""
    rows = mask.any(axis=1)
    if not rows.any():
        return None
    cols = mask.any(axis=0)
    return (
        int(np.argmax(rows)),
        int(np.argmax(cols)),
        int(len(rows) - 1 - np.argmax(rows[::-1])),
        int(len(cols) - 1 - np.argmax(cols[::-1])),
    )


@dataclass(frozen=True)
class MaskRegion:
    """A boolean mask crop plus its inclusive ``(r0, c0, r1, c1)`` in-frame box.

    Invariants, enforced at construction: ``crop.shape == (r1 - r0 + 1,
    c1 - c0 + 1)`` and the box lies inside ``frame_shape``. The crop need not
    be tight against its box (see :meth:`tightened`).
    """

    crop: np.ndarray
    bbox: tuple[int, int, int, int]
    frame_shape: tuple[int, int]

    def __post_init__(self) -> None:
        r0, c0, r1, c1 = self.bbox
        H, W = self.frame_shape
        if not (0 <= r0 <= r1 < H and 0 <= c0 <= c1 < W):
            raise ValueError(f"bbox {self.bbox} outside frame {self.frame_shape}")
        want = (r1 - r0 + 1, c1 - c0 + 1)
        if tuple(self.crop.shape) != want:
            raise ValueError(
                f"crop shape {tuple(self.crop.shape)} does not match bbox "
                f"{self.bbox} (expected {want})"
            )

    # --- construction ---------------------------------------------------

    @classmethod
    def from_full(cls, mask: np.ndarray) -> "MaskRegion | None":
        """Crop a frame-sized mask down to its own extent; ``None`` when empty."""
        m = np.asarray(mask, dtype=bool)
        H, W = int(m.shape[0]), int(m.shape[1])
        bbox = mask_extent(m)
        if bbox is None:
            return None
        r0, c0, r1, c1 = bbox
        return cls(m[r0 : r1 + 1, c0 : c1 + 1], (r0, c0, r1, c1), (H, W))

    def with_crop(self, crop: np.ndarray) -> "MaskRegion":
        """A region over the same box carrying a different selection."""
        return MaskRegion(crop, self.bbox, self.frame_shape)

    def tightened(self) -> "MaskRegion | None":
        """The same pixels, re-boxed to their own extent."""
        extent = mask_extent(self.crop)
        if extent is None:
            return None
        dr0, dc0, dr1, dc1 = extent
        r0, c0, _r1, _c1 = self.bbox
        return MaskRegion(
            self.crop[dr0 : dr1 + 1, dc0 : dc1 + 1],
            (r0 + dr0, c0 + dc0, r0 + dr1, c0 + dc1),
            self.frame_shape,
        )

    # --- reading --------------------------------------------------------

    @property
    def area(self) -> int:
        return int(self.crop.sum())

    def window(self, arr: np.ndarray) -> np.ndarray:
        """The view of a frame-sized array under this region's box, e.g.
        ``region.window(coverage)[region.crop] += 1``."""
        r0, c0, r1, c1 = self.bbox
        return arr[r0 : r1 + 1, c0 : c1 + 1]

    def rows_cols(self) -> tuple[np.ndarray, np.ndarray]:
        """Absolute ``(rows, cols)`` of the set pixels, in the row-major order
        ``np.where`` over the full mask returns."""
        rr, cc = np.where(self.crop)
        r0, c0, _r1, _c1 = self.bbox
        return rr + r0, cc + c0

    def to_full(self) -> np.ndarray:
        """A frame-sized boolean array."""
        full = np.zeros(self.frame_shape, dtype=bool)
        self.window(full)[...] = self.crop
        return full


__all__ = ["MaskRegion", "mask_extent"]
