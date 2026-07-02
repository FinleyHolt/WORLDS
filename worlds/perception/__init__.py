"""Robot-agnostic perception: observation crop + detection contract.

The SAM engine and SAM client are imported lazily by their consumers so that
``import worlds.perception`` stays lightweight (no torch, no model load): the
release talks to a SAM 3 endpoint over HTTP via ``sam3_1_client`` /
``sam3_1_video_adapter``.
"""

from worlds.perception.base import DetectedObject, GTObject, PerceptionAdapter
from worlds.perception.crop import MIN_VALID_MASK_PIXELS, crop_for_mask
from worlds.perception.observation import (
    BlockObservation,
    Observation,
    crop_observation,
    load_block_rasters,
)
from worlds.perception.sam3_1_video_adapter import Sam3_1VideoConceptsAdapter

__all__ = [
    "BlockObservation",
    "DetectedObject",
    "GTObject",
    "MIN_VALID_MASK_PIXELS",
    "Observation",
    "PerceptionAdapter",
    "Sam3_1VideoConceptsAdapter",
    "crop_for_mask",
    "crop_observation",
    "load_block_rasters",
]
