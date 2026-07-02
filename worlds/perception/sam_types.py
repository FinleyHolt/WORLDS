"""Lightweight perception detection type shared by the SAM client and the
reasoning/checkpoint paths.

Extracted from the (dropped) local SAM engine so importing the SAM HTTP client
never pulls torch: the SAM client talks to an HTTP endpoint and only
needs this dataclass to carry decoded detections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SamDetection:
    label: str
    score: float
    pixel_mask: np.ndarray
    pixel_bbox_rcrc: tuple[int, int, int, int]
    object_id: int
