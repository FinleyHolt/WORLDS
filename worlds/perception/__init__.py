"""Robot-agnostic perception: observation crop + detection contract.

The SAM engine and detect client are imported lazily by their consumers so
that ``import worlds.perception`` stays lightweight (no torch, no model
load): the runtime talks to a SAM 3.1 endpoint over HTTP via
``sam.detect_client``.
"""

from worlds.perception.detection import DetectedObject, PerceptionAdapter
from worlds.perception.examiner_view import MIN_VALID_MASK_PIXELS, Mark, render_marked_view
from worlds.perception.observation import (
    BlockObservation,
    Observation,
    crop_observation,
    load_block_rasters,
)

__all__ = [
    "BlockObservation",
    "DetectedObject",
    "MIN_VALID_MASK_PIXELS",
    "Mark",
    "Observation",
    "PerceptionAdapter",
    "crop_observation",
    "load_block_rasters",
    "render_marked_view",
]
