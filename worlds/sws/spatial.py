"""Shared spatial primitives for drone autonomy.

Pure geometric functions used by the graph's bake and runtime edges, the
Find / Inspect tools (search/llm/tools/), the projection
(``perception/geolocate.py``) and every reader that names a direction. No
domain-specific imports; only numpy and scipy (lazy-loaded).

The compass. Every bake's rows grow with northing (``row = (y - y_min) /
cell``, as ``worlds/perception/geolocate.py`` places a mask) and its columns
with easting, and every reader places a grid centroid in the world the same
way (:func:`cell_centre_xy`: ``x = x0 + (col + 0.5) * cell``,
``y = y0 + (row + 0.5) * cell``). So a
larger row is further north and a larger column further east, and a
bearing is degrees clockwise from north, ``atan2(d_east, d_north)``, whether
the offset is in grid cells or world metres. Everything that names a
direction (the baked and runtime edges, ``proximity``, Find and Inspect,
the stop packet, the Judge's neighbours block, the sweep) reads it here.

Key references:
    - Elongation / Orientation: PCA eigenvalue decomposition for shape
"""

from __future__ import annotations

import bisect
import math

import numpy as np

#: The eight compass directions, clockwise from north. A bearing names the
#: 45-degree wedge it falls in: north is [337.5, 22.5), northeast
#: [22.5, 67.5), and so on round. A baked edge stores its direction as an
#: index into this tuple.
COMPASS_8: tuple[str, ...] = (
    "north",
    "northeast",
    "east",
    "southeast",
    "south",
    "southwest",
    "west",
    "northwest",
)
# Each wedge's upper (exclusive) edge, north's first; past 337.5 is north again.
_WEDGE_UPPER_DEG: tuple[float, ...] = tuple(22.5 + 45.0 * k for k in range(8))

#: Each direction's own bearing, for a frame that faces it.
CARDINAL_BEARING_DEG: dict[str, float] = {d: 45.0 * k for k, d in enumerate(COMPASS_8)}

#: A direction and the wedge on each side of it: what a caller asking for a
#: direction is given ("north" admits northeast and northwest).
DIRECTION_GROUPS: dict[str, frozenset[str]] = {
    d: frozenset({COMPASS_8[k - 1], d, COMPASS_8[(k + 1) % 8]}) for k, d in enumerate(COMPASS_8)
}


def cell_centre_xy(row, col, origin_xy: tuple[float, float], cell_size_m: float):
    """World ``(x, y)`` of the centre of grid cell ``(row, col)``, given the
    grid's ``(x_min, y_min)`` origin: ``x0 + (col + 0.5) * cell`` east,
    ``y0 + (row + 0.5) * cell`` north. Elementwise on arrays; a fractional
    ``(row, col)``, such as a centroid, maps the same way."""
    return (
        origin_xy[0] + (col + 0.5) * cell_size_m,
        origin_xy[1] + (row + 0.5) * cell_size_m,
    )


def grid_distance_m(
    a_rc: tuple[float, float], b_rc: tuple[float, float], cell_size_m: float
) -> float:
    """Metres between two ``(row, col)`` grid points, ``cell_size_m`` per cell."""
    dr = float(b_rc[0]) - float(a_rc[0])
    dc = float(b_rc[1]) - float(a_rc[1])
    return ((dr * dr + dc * dc) ** 0.5) * cell_size_m


def compass_bearing_deg(d_north: float, d_east: float) -> float:
    """Degrees clockwise from north of an offset ``(d_north, d_east)``: a
    grid offset ``(d_row, d_col)`` or a world offset ``(dy, dx)``. 0.0 for
    no offset."""
    return math.degrees(math.atan2(d_east, d_north)) % 360.0


def grid_bearing_deg(src_rc: tuple[float, float], tgt_rc: tuple[float, float]) -> float:
    """The compass bearing from one ``(row, col)`` to another."""
    return compass_bearing_deg(
        float(tgt_rc[0]) - float(src_rc[0]), float(tgt_rc[1]) - float(src_rc[1])
    )


def compass_direction(bearing_deg: float) -> str:
    """The direction whose wedge holds a bearing."""
    return COMPASS_8[bisect.bisect_right(_WEDGE_UPPER_DEG, float(bearing_deg) % 360.0) % 8]


def offset_compass_indices(d_north: np.ndarray, d_east: np.ndarray) -> np.ndarray:
    """:func:`compass_direction` of each offset's bearing, over arrays, as
    indices into ``COMPASS_8``."""
    bearing = np.mod(np.degrees(np.arctan2(d_east, d_north)), 360.0)
    return np.searchsorted(_WEDGE_UPPER_DEG, bearing, side="right") % 8


def _bearing_if_apart(
    src_rc: tuple[float, float], tgt_rc: tuple[float, float]
) -> float | None:
    """The bearing from ``src_rc`` to ``tgt_rc``; ``None`` when they coincide."""
    dr = float(tgt_rc[0]) - float(src_rc[0])
    dc = float(tgt_rc[1]) - float(src_rc[1])
    if abs(dr) < 1e-9 and abs(dc) < 1e-9:
        return None
    return compass_bearing_deg(dr, dc)


def compute_orientation(rows: np.ndarray, cols: np.ndarray) -> tuple[float, float]:
    """PCA-based orientation angle and confidence for a feature.

    Parameters
    ----------
    rows, cols : ndarray
        Cell coordinates (integer grid positions).

    Returns
    -------
    (angle_deg, confidence)
        angle_deg : float in [0, 180), the long axis's compass bearing.
            0 = north-south, 45 = northeast-southwest, 90 = east-west.
        confidence : float in [0, 1]. 0 = round/ambiguous, 1 = perfectly linear.
    """
    if len(rows) <= 1:
        return 0.0, 0.0

    coords = np.column_stack(
        [rows.astype(float) - rows.mean(), cols.astype(float) - cols.mean()]
    )
    cov = np.cov(coords.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # eigh returns ascending order: eigenvalues[0]=minor, eigenvalues[1]=major

    major = max(float(eigenvalues[1]), 1e-9)
    minor = max(float(eigenvalues[0]), 0.0)
    confidence = round(1.0 - (minor / major), 3)

    # First principal component (largest eigenvalue) = eigenvectors[:, 1]
    pc = eigenvectors[:, 1]  # [row_component, col_component]
    angle_deg = compass_bearing_deg(float(pc[0]), float(pc[1]))
    # Collapse to [0, 180); features are undirected
    if angle_deg >= 180.0:
        angle_deg -= 180.0

    return round(angle_deg, 1), confidence


def cardinal_direction(
    src_row: float,
    src_col: float,
    tgt_row: float,
    tgt_col: float,
) -> str | None:
    """The compass direction from source to target point, of eight; ``None``
    when they coincide."""
    bearing = _bearing_if_apart((src_row, src_col), (tgt_row, tgt_col))
    return None if bearing is None else compass_direction(bearing)


def oriented_frame(
    anchor_centroid_rc: tuple[float, float],
    facing_rc: tuple[float, float] | None,
    anchor_orientation_deg: float | None = None,
    anchor_orientation_conf: float = 0.0,
    candidate_centroid_rc: tuple[float, float] | None = None,
    *,
    min_axis_conf: float,
) -> dict:
    """Resolve a from→to oriented frame over ANY anchor feature.

    The forward direction is resolved, never assumed, and the
    frame-of-reference is always tagged so the caller knows which frame
    it received. Anchor-agnostic: the anchor may be a building, a
    junction, a road, a park; no feature class is special.

    Resolution order:

    1. ``facing_rc`` given → forward = compass bearing(anchor → facing);
       ``frame_of_reference="relative"``, ``frame_basis="facing_point"``,
       ``axis_confidence=1.0``.
    2. else an oriented anchor (``anchor_orientation_deg`` set,
       ``anchor_orientation_conf >= min_axis_conf``) → forward = the
       feature's own principal axis; ``frame_of_reference="intrinsic"``,
       ``frame_basis="anchor_principal_axis"``. The PCA axis is
       undirected [0, 180); the +forward sense is the half pointing
       toward ``candidate_centroid_rc`` when given (a deterministic axis
       tie-break that orients the axis, never selects a candidate). With
       no candidate hint the raw [0, 180) bearing is kept.
    3. else ``frame_of_reference="underdetermined"``,
       ``forward_bearing_deg=None``.

    Returns ``{forward_bearing_deg, frame_of_reference, frame_basis,
    axis_confidence}``.
    """
    if facing_rc is not None:
        fwd = _bearing_if_apart(anchor_centroid_rc, facing_rc)
        if fwd is not None:
            return {
                "forward_bearing_deg": round(fwd, 1),
                "frame_of_reference": "relative",
                "frame_basis": "facing_point",
                "axis_confidence": 1.0,
            }

    if (
        anchor_orientation_deg is not None
        and float(anchor_orientation_conf) >= min_axis_conf
    ):
        axis = float(anchor_orientation_deg) % 180.0
        if candidate_centroid_rc is not None:
            to_cand = _bearing_if_apart(anchor_centroid_rc, candidate_centroid_rc)
            if to_cand is not None:
                opp = (axis + 180.0) % 360.0
                d_axis = min((axis - to_cand) % 360.0, (to_cand - axis) % 360.0)
                d_opp = min((opp - to_cand) % 360.0, (to_cand - opp) % 360.0)
                axis = axis if d_axis <= d_opp else opp
        return {
            "forward_bearing_deg": round(axis % 360.0, 1),
            "frame_of_reference": "intrinsic",
            "frame_basis": "anchor_principal_axis",
            "axis_confidence": round(float(anchor_orientation_conf), 3),
        }

    return {
        "forward_bearing_deg": None,
        "frame_of_reference": "underdetermined",
        "frame_basis": "none",
        "axis_confidence": 0.0,
    }


def project_in_frame(
    forward_bearing_deg: float,
    anchor_centroid_rc: tuple[float, float],
    point_rc: tuple[float, float],
    cell_size_m: float,
) -> dict:
    """Signed (forward, left) metres of a point in the anchor frame.

    The forward unit vector follows the compass bearing (0 = north, a
    larger row); left is forward rotated 90° counter-clockwise, so +left
    is the traveller's left hand when facing forward. Raw signed metres
    only, with no side label, nothing rounded to an answer.
    """
    b = math.radians(float(forward_bearing_deg) % 360.0)
    # A unit step at bearing b is (d_north, d_east) = (cos b, sin b), and a
    # row step is a step north.
    f_dr, f_dc = math.cos(b), math.sin(b)
    bl = math.radians((float(forward_bearing_deg) - 90.0) % 360.0)
    l_dr, l_dc = math.cos(bl), math.sin(bl)
    dr_m = (point_rc[0] - anchor_centroid_rc[0]) * float(cell_size_m)
    dc_m = (point_rc[1] - anchor_centroid_rc[1]) * float(cell_size_m)
    return {
        "forward_m": round(dr_m * f_dr + dc_m * f_dc, 1),
        "left_m": round(dr_m * l_dr + dc_m * l_dc, 1),
    }
