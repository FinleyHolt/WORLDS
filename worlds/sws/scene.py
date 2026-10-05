"""LabelMask primitive.

A scene is an unordered ``list[LabelMask]``. Each ``LabelMask`` carries an
open-vocabulary ``label``, a boolean ``mask`` on the grid, a ``source`` tag
naming the ingest path or detector that produced it, and a free-form
``metadata`` dict. Multiple masks with the same label coexist, one per
observed instance. Unlabelled cells are simply not covered by any mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True, eq=False)
class LabelMask:
    """A single labelled boolean region on the tile grid.

    ``priority_hint`` rides the scene's on-disk format
    (``worlds.bench.adapter.save_scene``); the belief renderer is
    render-spec-only and ignores it.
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
