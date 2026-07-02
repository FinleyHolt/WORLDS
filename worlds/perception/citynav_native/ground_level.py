"""Upstream CityNav per-block ground levels + map bounds.

Re-exported verbatim from the pinned upstream checkout
(``gsamllavanav/mapdata.py`` in the ``third_party/citynav`` submodule)
so the observation math — view-square side = ``2·(z − GROUND_LEVEL[map])``
— provably uses upstream's own numbers. See ``VENDOR.md``.
"""

from __future__ import annotations

from ._upstream import upstream_root

upstream_root()

from gsamllavanav.mapdata import (  # noqa: E402
    GROUND_LEVEL,
    MAP_BOUNDS,
    Bounds,
)

__all__ = ["GROUND_LEVEL", "MAP_BOUNDS", "Bounds"]
