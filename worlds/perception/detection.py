"""Perception contract: detection dataclass and adapter protocol.

Perception layers convert an observation + pose (+ optional instruction hint)
into a list of detected objects. Each detection carries enough metadata for a
caller to promote it into a spatial graph, wrap it as evidence, or dedup it
across steps (none of which is perception's job).

All adapters are callable via ``adapter.detect(obs, pose_xy, instruction_hint)``.
The shipped adapter (:class:`perception.sam.detect_client.SamDetectClient`)
posts one crop per call to the SAM 3.1 service and returns masks with a stable
``metadata["track_id"]`` the graph upsert uses to re-identify objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from worlds.perception.observation import Observation
from worlds.util.mask_region import MaskRegion


@dataclass
class DetectedObject:
    """A single runtime-detected object in world coordinates."""

    world_xy: tuple[float, float]  # Centroid in world frame (metres)
    label: str  # Free-form class-less label ("car", "building", ...)
    confidence: float  # [0, 1]
    class_hint: str = "pois"  # Coarse class bucket for downstream graphs
    description: str | None = None  # Free-form descriptor (optional)
    embedding: list[float] | None = None  # Optional vector for dedup / re-id
    source_tier: str = "synthetic"  # "synthetic" | "sam3_1_image" | ...
    metadata: dict = field(default_factory=dict)  # provenance, bbox, track_id, ...
    attributes: dict[str, str] = field(default_factory=dict)
    # Open-vocab semantic attributes per detection (color, material, text_span,
    # ...). Callers typically fold these into a graph node's
    # semantic_attributes as {key: {value: 1}} counters. Synthetic perception
    # leaves this empty; real adapters populate it.

    # Optional segmentation mask, as a crop plus where it sits in the frame
    # (see ``worlds.util.mask_region``). Populated by segmentation-capable
    # adapters. When present, the downstream geolocator projects it onto the
    # tile grid and the runtime upsert consumes the resulting ground mask.
    #
    # A region, not a frame-sized array with a box beside it: at the ortho
    # crop's model-input size a frame-sized mask costs 4 MP per detection and
    # every consumer re-scanned the whole frame to rediscover a box the wire
    # already carried.
    mask: MaskRegion | None = None

    @property
    def pixel_mask(self):
        """The mask as a frame-sized bool array, or ``None``.

        The boundary conversion, for consumers that index the frame with it
        (the examiner crop, the step record). Inside the pipeline work through
        the region instead: this materialises ``frame_shape`` per call.
        """
        return None if self.mask is None else self.mask.to_full()

    @property
    def pixel_bbox(self) -> tuple[int, int, int, int] | None:
        """Inclusive ``(row_min, col_min, row_max, col_max)`` in frame pixels."""
        return None if self.mask is None else self.mask.bbox


class PerceptionAdapter(Protocol):
    def detect(
        self,
        obs: Observation,
        pose_xy: tuple[float, float],
        instruction_hint: str | None = None,
    ) -> list[DetectedObject]: ...
