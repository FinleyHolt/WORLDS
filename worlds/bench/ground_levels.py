"""Per-block ground elevation helpers over the upstream CityNav table.

The table itself comes from the pinned upstream checkout
(``gsamllavanav/mapdata.py`` in the ``third_party/citynav`` submodule),
re-exported via ``worlds.perception.citynav_native.ground_level`` so
there is exactly one source of truth. The numbers are CityNav's own
ground-elevation extraction (lowest-point percentile of each PLY).

Used by the runner to derive per-pose ground elevation for the altitude
executor and the orthographic viewpoint picker.
"""

from __future__ import annotations

from worlds.perception.citynav_native.ground_level import GROUND_LEVEL

__all__ = ["GROUND_LEVEL", "ground_level_for_block", "ground_level_for_city"]


# City-wide median ground levels, used as a fallback when a pose is over a
# block we don't have a per-block entry for (e.g. perimeter outside any
# block's PLY footprint). Median is more robust to outliers than mean.
_CITY_MEDIANS: dict[str, float] = {
    "birmingham": 9.069972432079426,  # block_7 — close to mean
    "cambridge": 37.940351251848824,  # block_15
}


def ground_level_for_block(block_name: str) -> float | None:
    """Return ``GROUND_LEVEL[block_name]`` or ``None`` if unknown."""
    return GROUND_LEVEL.get(block_name)


def ground_level_for_city(city: str) -> float | None:
    """Median ground level across all blocks for a city, used as a fallback."""
    return _CITY_MEDIANS.get(city)
