"""Shared spatial primitives for drone autonomy.

Pure geometric functions used by the Find / Inspect tools (search/llm/tools/), renderer,
feature enrichment, and case generation. No domain-specific imports;
only numpy and scipy (lazy-loaded).

Key references:
    - AVS: Regier & Carlson (2001) Attentional Vector Sum model
    - Elongation / Orientation: PCA eigenvalue decomposition for shape
"""

from __future__ import annotations

import math
import os

import numpy as np


def row_sign() -> float:
    """Which way the grid's rows run, as the sign a row difference takes
    before it becomes a bearing. The compass here reads a larger row as
    further south, the image convention. ``SEARCH_ROWS_NORTHWARD=1`` says
    this bake's rows grow with northing instead (``tiles/roble_v1``,
    whose rows follow the georef's y), so north is a smaller row
    difference negated. The CityNav bakes' rows grow with y as well and
    their georef puts y on northing; they keep the image reading until
    a switch is paired against the baseline ledger.
    """
    return -1.0 if os.environ.get("SEARCH_ROWS_NORTHWARD") == "1" else 1.0

# Default CityNav tile resolution: 5 m per grid cell.
CELL_SIZE = 5.0


def compute_orientation(rows: np.ndarray, cols: np.ndarray) -> tuple[float, float]:
    """PCA-based orientation angle and confidence for a feature.

    Parameters
    ----------
    rows, cols : ndarray
        Cell coordinates (integer grid positions).

    Returns
    -------
    (angle_deg, confidence)
        angle_deg : float in [0, 180). 0 = north-south, 90 = east-west.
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
    # atan2(dc, -dr): compass bearing (0=north) in row-south/col-east grid
    angle_rad = math.atan2(float(pc[1]), -row_sign() * float(pc[0]))
    angle_deg = math.degrees(angle_rad) % 360.0
    # Collapse to [0, 180); features are undirected
    if angle_deg >= 180.0:
        angle_deg -= 180.0

    return round(angle_deg, 1), confidence


def cardinal_direction(
    src_row: float,
    src_col: float,
    tgt_row: float,
    tgt_col: float,
    n_ways: int = 4,
) -> str | None:
    """Cardinal direction from source to target point.

    Parameters
    ----------
    n_ways : int
        4 for N/S/E/W, 8 for N/NE/E/SE/S/SW/W/NW.

    Returns None if source and target coincide (4-way only).
    """
    dr = row_sign() * (tgt_row - src_row)
    dc = tgt_col - src_col

    if n_ways == 8:
        if abs(dr) < 1e-6 and abs(dc) < 1e-6:
            return None
        angle = math.atan2(dc, -dr)
        deg = math.degrees(angle) % 360
        dirs8 = [
            "north",
            "northeast",
            "east",
            "southeast",
            "south",
            "southwest",
            "west",
            "northwest",
        ]
        idx = int((deg + 22.5) / 45) % 8
        return dirs8[idx]

    # 4-way
    if abs(dr) < 1e-6 and abs(dc) < 1e-6:
        return None
    if abs(dr) >= abs(dc):
        return "south" if dr > 0 else "north"
    return "east" if dc > 0 else "west"


def _compass_bearing_deg(
    src: tuple[float, float], tgt: tuple[float, float]
) -> float | None:
    """Compass bearing src → tgt in degrees. N=0, E=90, S=180, W=270.

    Same convention as ``compute_orientation`` and the graph builder
    (``atan2(-dr, dc)``). Returns None when the points coincide.
    """
    dr = row_sign() * (tgt[0] - src[0])
    dc = tgt[1] - src[1]
    if abs(dr) < 1e-9 and abs(dc) < 1e-9:
        return None
    return (90.0 - math.degrees(math.atan2(-dr, dc))) % 360.0


def oriented_frame(
    anchor_centroid_rc: tuple[float, float],
    facing_rc: tuple[float, float] | None,
    anchor_orientation_deg: float | None = None,
    anchor_orientation_conf: float = 0.0,
    candidate_centroid_rc: tuple[float, float] | None = None,
    *,
    min_axis_conf: float = 0.35,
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
        fwd = _compass_bearing_deg(anchor_centroid_rc, facing_rc)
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
            to_cand = _compass_bearing_deg(anchor_centroid_rc, candidate_centroid_rc)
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
    cell_size_m: float = CELL_SIZE,
) -> dict:
    """Signed (forward, left) metres of a point in the anchor frame.

    The forward unit vector follows the compass bearing (N=0, row
    decreasing); left is forward rotated 90° counter-clockwise, so
    +left is the traveller's left hand when facing forward. Raw signed
    metres only, with no side label, nothing rounded to an answer.
    """
    b = math.radians(float(forward_bearing_deg) % 360.0)
    # Forward unit in (drow, dcol): bearing 0 (north) → row decreases.
    f_dr, f_dc = -math.cos(b), math.sin(b)
    bl = math.radians((float(forward_bearing_deg) - 90.0) % 360.0)
    l_dr, l_dc = -math.cos(bl), math.sin(bl)
    dr_m = (point_rc[0] - anchor_centroid_rc[0]) * float(cell_size_m)
    dc_m = (point_rc[1] - anchor_centroid_rc[1]) * float(cell_size_m)
    return {
        "forward_m": round(dr_m * f_dr + dc_m * f_dc, 1),
        "left_m": round(dr_m * l_dr + dc_m * l_dc, 1),
    }
