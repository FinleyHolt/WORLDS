"""Perception contract: the detection dataclass the segmenter
(``sam.detect_client.SamDetectClient``) returns, with the stable
``metadata["track_id"]`` the graph upsert re-identifies objects by.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from worlds.util.mask_region import MaskRegion


@dataclass
class DetectedObject:
    """A single runtime-detected object in world coordinates."""

    world_xy: tuple[float, float]  # Centroid in world frame (metres)
    label: str  # Free-form class-less label ("car", "building", ...)
    confidence: float  # [0, 1]
    # The segmentation mask as a crop plus its in-frame box.
    mask: MaskRegion
    class_hint: str = "pois"  # The graph category it files under (class_hint.py)
    source_tier: str = "sam3_1_image"  # the perception tier that produced it
    metadata: dict = field(default_factory=dict)  # provenance, bbox, track_id, ...
    attributes: dict[str, str] = field(default_factory=dict)
    # The colour read (``color``, ``color_conf``), folded into a node's
    # semantic_attributes as {key: {value: 1}} counters.

    @property
    def pixel_bbox(self) -> tuple[int, int, int, int]:
        """Inclusive ``(row_min, col_min, row_max, col_max)`` in frame pixels."""
        return self.mask.bbox
