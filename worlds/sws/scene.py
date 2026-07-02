"""LabelMask primitive and int-grid compatibility helpers.

A scene is an unordered ``list[LabelMask]``. Each ``LabelMask`` carries an
open-vocabulary ``label``, a boolean ``mask`` on the grid, a ``source`` tag
naming the ingest path or detector that produced it, and a free-form
``metadata`` dict. Multiple masks with the same label coexist — one per
observed instance. Unlabelled cells are simply not covered by any mask.

Two helpers bridge the label+mask representation to the int-grid
contract used by consumers outside ``worlds/sws`` and
``worlds/search`` (the dashboard heatmap):

``scene_to_label_code_grid``
    Composite a scene into an int grid by looking up each mask's label in
    a caller-supplied ``label -> code`` map. Higher ``priority_hint`` wins
    when masks overlap.

``label_code_grid_to_scene``
    Split an int grid back into one ``LabelMask`` per unique code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


@dataclass(frozen=True, eq=False)
class LabelMask:
    """A single labelled boolean region on the tile grid.

    ``priority_hint`` is used only by the int-grid composition helpers
    below; the belief renderer is render-spec-only and ignores it.
    """

    label: str
    mask: np.ndarray
    source: str
    metadata: dict = field(default_factory=dict)
    priority_hint: float = 0.0

    def __post_init__(self) -> None:
        if self.mask.dtype != np.bool_:
            raise TypeError(f"LabelMask.mask must be bool, got {self.mask.dtype}")
        if self.mask.ndim != 2:
            raise ValueError(f"LabelMask.mask must be 2-D, got shape {self.mask.shape}")

    @property
    def grid_shape(self) -> tuple[int, int]:
        return self.mask.shape  # type: ignore[return-value]

    @property
    def cell_count(self) -> int:
        return int(self.mask.sum())


def scene_to_label_code_grid(
    scene: list[LabelMask],
    label_code_map: Mapping[str, int],
    grid_shape: tuple[int, int],
    default: int = 0,
) -> np.ndarray:
    """Composite a scene into an int grid using a caller-supplied label map.

    Masks are painted in ascending ``priority_hint`` order so higher-priority
    labels overwrite lower-priority ones where they overlap. Labels absent
    from ``label_code_map`` contribute nothing. Cells that no mask claims
    keep ``default``.
    """
    grid = np.full(grid_shape, default, dtype=np.int32)
    ordered = sorted(scene, key=lambda m: m.priority_hint)
    for lm in ordered:
        if lm.mask.shape != grid_shape:
            raise ValueError(
                f"LabelMask shape {lm.mask.shape} does not match grid {grid_shape}"
            )
        code = label_code_map.get(lm.label)
        if code is None:
            continue
        grid[lm.mask] = code
    return grid


def label_code_grid_to_scene(
    grid: np.ndarray,
    code_label_map: Mapping[int, str],
    *,
    source: str,
    default_priority: Mapping[str, float] | None = None,
) -> list[LabelMask]:
    """Split an int class grid into one ``LabelMask`` per unique code present.

    Codes not in ``code_label_map`` are dropped. Empty classes (no cells)
    are not emitted. ``default_priority`` maps labels to their
    ``priority_hint``; missing entries default to ``0.0``.
    """
    out: list[LabelMask] = []
    priorities = dict(default_priority or {})
    for code, label in code_label_map.items():
        mask = grid == code
        if not mask.any():
            continue
        out.append(
            LabelMask(
                label=label,
                mask=mask,
                source=source,
                metadata={},
                priority_hint=priorities.get(label, 0.0),
            )
        )
    return out
