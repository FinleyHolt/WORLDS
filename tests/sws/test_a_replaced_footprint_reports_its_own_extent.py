"""Inspect's extent follows a node's latest footprint.

``MaskCache.long_short_extent_m`` is cached per fid; a tracked node whose
footprint the next sighting replaces reports the new footprint's extent,
not the one first measured.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph.mask_cache import MaskCache


def _rect(r0: int, c0: int, rows: int, cols: int, W: int) -> dict:
    rr, cc = np.meshgrid(np.arange(r0, r0 + rows), np.arange(c0, c0 + cols), indexing="ij")
    return {
        "cells_flat": (rr * W + cc).ravel().astype(np.int32),
        "centroid": (float(rr.mean()), float(cc.mean())),
        "cell_count": rows * cols,
    }


def test_a_replaced_footprint_reports_its_own_extent():
    cache = MaskCache((50, 50), cell_size_m=2.0)
    cache.add("detected_0", **_rect(10, 10, 2, 2, 50))
    assert cache.long_short_extent_m("detected_0") == (4.0, 4.0)
    cache.replace("detected_0", **_rect(10, 10, 2, 10, 50))
    assert cache.long_short_extent_m("detected_0") == (20.0, 4.0)


def test_a_one_cell_footprint_is_one_cell_each_way():
    """np.cov of a single cell is NaN; the extent served must not be."""
    cache = MaskCache((50, 50), cell_size_m=2.0)
    cache.add("detected_1", **_rect(7, 7, 1, 1, 50))
    assert cache.long_short_extent_m("detected_1") == (2.0, 2.0)
