"""Grid-to-world conversion for the feature tour."""

from __future__ import annotations


def grid_to_world_xy(
    gr: float,
    gc: float,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
) -> tuple[float, float]:
    """Convert a fractional grid ``(gr, gc)`` to its world-XY cell centre
    (metres), given the tile ``bounds`` origin and ``cell_size_m``."""
    x_min, y_min, _, _ = bounds
    return (
        float(x_min + (gc + 0.5) * cell_size_m),
        float(y_min + (gr + 0.5) * cell_size_m),
    )
