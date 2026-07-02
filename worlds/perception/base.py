"""Perception contract: detection dataclass, adapter protocol, GT seed type.

Perception layers convert an observation + pose (+ optional instruction hint)
into a list of detected objects. Each detection carries enough metadata for a
caller to promote it into a spatial graph, wrap it as evidence, or dedup it
across steps — none of which is perception's job.

All adapters are callable via ``adapter.detect(obs, pose_xy, instruction_hint)``.
The synthetic tier reads a ground-truth landmark list; the real tier
(:class:`perception.sam3_1_video_adapter.Sam3_1VideoConceptsAdapter`) streams
frames through SAM 3.1 Video and returns tracked masks with a stable
``metadata["track_id"]`` the graph upsert uses to re-identify objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from worlds.perception.observation import Observation


@dataclass
class DetectedObject:
    """A single runtime-detected object in world coordinates."""

    world_xy: tuple[float, float]  # Centroid in world frame (metres)
    label: str  # Free-form class-less label ("car", "building", ...)
    confidence: float  # [0, 1]
    class_hint: str = "pois"  # Coarse class bucket for downstream graphs
    description: str | None = None  # Free-form descriptor (optional)
    embedding: list[float] | None = None  # Optional vector for dedup / re-id
    source_tier: str = "synthetic"  # "synthetic" | "sam3_1_video" | "segformer" | ...
    metadata: dict = field(default_factory=dict)  # provenance, bbox, track_id, ...
    attributes: dict[str, str] = field(default_factory=dict)
    # Open-vocab semantic attributes per detection (color, material, text_span,
    # ...). Callers typically fold these into a graph node's
    # semantic_attributes as {key: {value: 1}} counters. Synthetic perception
    # leaves this empty; real adapters populate it.

    # Optional segmentation mask in *crop-pixel* coordinates (matches
    # ``Observation.semantic.shape`` — ``(crop_h, crop_w)`` bool array).
    # Populated by segmentation-capable adapters (real SAM/SegFormer paths
    # or the synthetic disc-mask mode). When present, the downstream
    # geolocator projects the pixel polygon onto the tile grid and the
    # runtime upsert consumes the resulting ground mask.
    pixel_mask: object | None = None  # np.ndarray[bool] of shape (crop_h, crop_w)
    # (row_min, col_min, row_max, col_max) in crop-pixel space. Derived from
    # ``pixel_mask`` on demand when absent.
    pixel_bbox: tuple[int, int, int, int] | None = None


@dataclass
class GTObject:
    """A single ground-truth landmark used to seed the synthetic detector.

    Robot-agnostic: any benchmark that has a GT landmark set (CityNav,
    Matterport, a warehouse layout, etc.) adapts its native schema into a
    list[GTObject] at its own seam. Perception never sees the native schema.
    """

    world_xy: tuple[float, float]  # Centroid in world frame (metres)
    label: str  # Display / readable name
    class_hint: str  # Coarse class bucket that downstream graphs use
    object_type: str  # Raw source-dataset type string (for metadata)
    id: int | str  # Stable source-dataset identifier


class PerceptionAdapter(Protocol):
    def detect(
        self,
        obs: Observation,
        pose_xy: tuple[float, float],
        instruction_hint: str | None = None,
    ) -> list[DetectedObject]: ...
