"""Robot-agnostic perception: observation crop + detection contract.

The SAM detect client is imported lazily by its consumers so that
``import worlds.perception`` stays lightweight: the runtime talks to a SAM 3.1
endpoint over HTTP via ``sam.detect_client``.
"""

from worlds.perception.detection import DetectedObject, PerceptionAdapter
from worlds.perception.examiner_view import MIN_VALID_MASK_PIXELS, Mark, render_marked_view
from worlds.perception.observation import Observation, crop_observation

__all__ = [
    "DetectedObject",
    "MIN_VALID_MASK_PIXELS",
    "Mark",
    "Observation",
    "PerceptionAdapter",
    "crop_observation",
    "render_marked_view",
]
