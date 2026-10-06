"""The compass Find and Inspect report on.

The graph answers directional queries by eight compass bearings (paper
§III-B, "Spatial relations"). A bearing is degrees clockwise from north
between two grid centroids, on the graph's one row convention
(``worlds.sws.spatial.row_sign``: a larger row is south unless the bake's
rows run north). A direction is the 45-degree wedge a bearing falls in, and
a direction a caller filters by matches its own wedge and the two beside it.
"""

from __future__ import annotations

import math

from worlds.sws.spatial import row_sign


_DIRECTION_WEDGES: list[tuple[float, float, str]] = [
    # (lower_deg_inclusive, upper_deg_exclusive, name)
    # Compass 0=N, 90=E, 180=S, 270=W. Wedge width 45 degrees.
    (337.5, 360.0, "north"),
    (0.0, 22.5, "north"),
    (22.5, 67.5, "northeast"),
    (67.5, 112.5, "east"),
    (112.5, 157.5, "southeast"),
    (157.5, 202.5, "south"),
    (202.5, 247.5, "southwest"),
    (247.5, 292.5, "west"),
    (292.5, 337.5, "northwest"),
]


def _bearing_to_direction(bearing_deg: float) -> str:
    """Snap a compass bearing in [0, 360) to an 8-point wedge name."""
    b = float(bearing_deg) % 360.0
    for lo, hi, name in _DIRECTION_WEDGES:
        if lo <= b < hi:
            return name
    return "north"


def _centroid_bearing_deg(src: tuple[float, float], tgt: tuple[float, float]) -> float:
    """Compass bearing from src to tgt in degrees. N=0, E=90, S=180, W=270.

    Mirrors the on-the-fly fallback in ``get_feature_context`` so the value
    matches what the reasoner sees under ``related[].direction`` and what the
    builder writes onto ``SpatialEdge.centroid_direction``.
    """
    sr, sc = float(src[0]), float(src[1])
    tr, tc = float(tgt[0]), float(tgt[1])
    dr = tr - sr
    dc = tc - sc
    if abs(dr) < 1e-9 and abs(dc) < 1e-9:
        return 0.0
    angle_rad = math.atan2(-row_sign() * dr, dc)  # math convention, +y up = -dr
    return round((90.0 - math.degrees(angle_rad)) % 360.0, 1)


# For grouping neighbours into "same short-side". When the short-side
# direction is "east", neighbours whose centroid_direction is "east",
# "northeast", or "southeast" count as on that side. This expands the
# narrow short-side wedge to a half-plane so that neighbours with
# slightly off-axis bearings still register.
_DIRECTION_GROUP_FOR_WEDGE: dict[str, set[str]] = {
    "north": {"north", "northeast", "northwest"},
    "south": {"south", "southeast", "southwest"},
    "east": {"east", "northeast", "southeast"},
    "west": {"west", "northwest", "southwest"},
    "northeast": {"northeast", "north", "east"},
    "northwest": {"northwest", "north", "west"},
    "southeast": {"southeast", "south", "east"},
    "southwest": {"southwest", "south", "west"},
}
