"""Perception contract: the detection dataclass.

The segmenter (:class:`perception.sam.detect_client.SamDetectClient`) converts
an observation into a list of detected objects, via ``detect(obs)``. Each
detection carries enough metadata for a caller to promote it into a spatial
graph, wrap it as evidence, or dedup it across steps (none of which is
perception's job), including a stable ``metadata["track_id"]`` the graph
upsert uses to re-identify objects.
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
    class_hint: str = "pois"  # The graph category it files under (class_hint.py)
    description: str | None = None  # Free-form descriptor (optional)
    source_tier: str = "sam3_1_image"  # the perception tier that produced it
    metadata: dict = field(default_factory=dict)  # provenance, bbox, track_id, ...
    attributes: dict[str, str] = field(default_factory=dict)
    # Open-vocab semantic attributes per detection (color, material, text_span,
    # ...). Callers typically fold these into a graph node's
    # semantic_attributes as {key: {value: 1}} counters.

    # Optional segmentation mask, as a crop plus where it sits in the frame
    # (see ``worlds.util.mask_region``), so a detection costs its object's
    # pixels, not the frame's. When present, the downstream geolocator
    # projects it onto the tile grid and the runtime upsert consumes the
    # resulting ground mask.
    mask: MaskRegion | None = None

    @property
    def pixel_bbox(self) -> tuple[int, int, int, int] | None:
        """Inclusive ``(row_min, col_min, row_max, col_max)`` in frame pixels."""
        return None if self.mask is None else self.mask.bbox
