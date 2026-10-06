"""LabelMask primitive, and the scene's on-disk sidecar.

A scene is an unordered ``list[LabelMask]``. Each ``LabelMask`` carries an
open-vocabulary ``label``, a boolean ``mask`` on the grid, a ``source`` tag
naming the ingest path or detector that produced it, and a free-form
``metadata`` dict. Multiple masks with the same label coexist, one per
observed instance. Unlabelled cells are simply not covered by any mask.

A block's bake writes its scene as a ``<block>_scene.npz`` sidecar
(:func:`save_scene`) and an episode reads it back (:func:`load_scene`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class LabelMask:
    """A single labelled boolean region on the tile grid.

    ``priority_hint`` rides the scene's on-disk format
    (:func:`save_scene`); the belief renderer is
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


def save_scene(path: Path, scene: list[LabelMask], grid_shape: tuple[int, int]) -> None:
    """Persist a ``list[LabelMask]`` as a ``.npz`` file.

    Layout: ``labels`` (U-array), ``masks`` ((N, H, W) bool), ``sources``
    (U-array), ``priority_hints`` (float32), ``grid_shape`` (2,).
    """
    H, W = grid_shape
    if scene:
        labels = np.array([lm.label for lm in scene], dtype=object)
        masks = np.stack([lm.mask for lm in scene], axis=0).astype(bool)
        sources = np.array([lm.source for lm in scene], dtype=object)
        priorities = np.array([lm.priority_hint for lm in scene], dtype=np.float32)
    else:
        labels = np.array([], dtype=object)
        masks = np.zeros((0, H, W), dtype=bool)
        sources = np.array([], dtype=object)
        priorities = np.zeros((0,), dtype=np.float32)
    np.savez_compressed(
        path,
        labels=labels,
        masks=masks,
        sources=sources,
        priority_hints=priorities,
        grid_shape=np.array([H, W], dtype=np.int32),
    )


def load_scene(path: Path) -> tuple[list[LabelMask], tuple[int, int]]:
    """Load a ``_scene.npz`` sidecar back into a ``list[LabelMask]`` + grid shape."""
    data = np.load(path, allow_pickle=True)
    H, W = (int(v) for v in data["grid_shape"])
    labels = [str(x) for x in data["labels"]]
    masks = np.asarray(data["masks"], dtype=bool)
    sources = [str(x) for x in data["sources"]]
    priorities = [float(x) for x in data["priority_hints"]]
    scene = [
        LabelMask(
            label=labels[i],
            mask=masks[i],
            source=sources[i],
            metadata={},
            priority_hint=priorities[i],
        )
        for i in range(len(labels))
    ]
    return scene, (H, W)
