"""Sensor parameterisation.

One dataclass (`SensorSpec`) carries the camera geometry plus an
operator-readable ``description``; one registry (`_REGISTRY`) and one
constructor (`resolve_sensor`) turn a registered string name into a
fully-populated spec.

On the CityNav path the observation itself is the nadir orthographic
crop (which ignores the intrinsics); the spec's ``description`` is the
LIVE part — it is patched into the system prompt of every LLM agent
that picks visual concepts (parse-compile reasoner, scout subagent), so
``gimbal_1008_90``'s description shapes the prompts that produced the
benchmark number. Do not edit registered descriptions for
paper-comparable runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics: field of view plus image dimensions.

    The four properties derive the standard pinhole matrix entries
    (focal lengths ``fx``/``fy`` in pixels, principal point ``cx``/``cy``)
    from the FOV and image size.
    """

    hfov_deg: float
    vfov_deg: float
    image_width: int
    image_height: int

    @property
    def fx(self) -> float:
        """Horizontal focal length in pixels, derived from HFOV and image width."""
        return self.image_width / (2.0 * np.tan(np.deg2rad(self.hfov_deg) / 2.0))

    @property
    def fy(self) -> float:
        """Vertical focal length in pixels, derived from VFOV and image height."""
        return self.image_height / (2.0 * np.tan(np.deg2rad(self.vfov_deg) / 2.0))

    @property
    def cx(self) -> float:
        """Principal-point x (image centre column, in pixels)."""
        return self.image_width / 2.0

    @property
    def cy(self) -> float:
        """Principal-point y (image centre row, in pixels)."""
        return self.image_height / 2.0


@dataclass(frozen=True)
class SensorSpec:
    """Per-sensor geometry. Immutable.

    ``mount_pitch_deg`` is positive-down in the body frame (+15 = forward
    tilt, +90 = nadir). Range fields default to a short-range depth camera's
    usable envelope; body offsets default to the fixed camera mount pose.
    """

    name: str
    intrinsics: CameraIntrinsics
    mount_pitch_deg: float
    max_range_m: float = 30.0
    min_range_m: float = 0.3
    world_yaw_deg: float = 0.0
    mount_roll_deg: float = 0.0
    depth_subsample: int = 4
    body_offset_x: float = 0.12
    body_offset_y: float = 0.0
    body_offset_z: float = -0.05
    description: str = ""
    """Operator-readable summary of what this rig observes and what it
    does NOT observe. Patched into the system prompt of every LLM agent
    that picks visual concepts (parse-compile reasoner, scout subagent) so
    the agent does not request SAM segmentations the geometry cannot
    confirm. Every entry in ``_REGISTRY`` populates this field."""

    @property
    def focal_length_px(self) -> float:
        """Focal length in pixels, derived from HFOV and image width."""
        return self.intrinsics.image_width / (
            2.0 * math.tan(math.radians(self.intrinsics.hfov_deg / 2.0))
        )


_GIMBAL_1008_INTRINSICS = CameraIntrinsics(
    hfov_deg=90.0, vfov_deg=90.0, image_width=1008, image_height=1008
)


_GIMBAL_1008_90_DESCRIPTION = (
    "RGB-D, 1008×1008 square FOV (90° HFOV × 90° VFOV). Generic gimbaled "
    "sensor sized to SAM 3.1's native input resolution (no resize "
    "artefacts) and the widest rectilinear FOV that stays in SAM's "
    "training distribution. The 2-axis gimbal supplies runtime pitch "
    "(0 = level forward, 90 = nadir) and yaw (0 = body forward) per "
    "render call; mount pitch is 0 at the spec level so the gimbal's "
    "value is the camera pitch verbatim.\n\n"
    "OBSERVABILITY (use this to judge whether absent attributes are "
    "evidence-against vs simply not-surfaceable). The pitch bands "
    "overlap; treat them as guidance, not hard cutoffs:\n"
    "  gimbal pitch ≳ 60 (close to nadir):\n"
    "    Reliable: roof colour, roof shape, roof material; ground-level "
    "objects directly beneath (cars, dumpsters, road markings, "
    "footpaths); footprint shape of buildings and parking lots; "
    "top-down spatial relations (north-of, south-of, between).\n"
    "    Unreliable: wall colour, facade detail, storey count, "
    "vertical extent of the centred subject.\n"
    "  gimbal pitch ∈ [30, 60] (oblique):\n"
    "    Reliable: facade colour, wall-mounted signage, storey count, "
    "rough building height of the centred subject; relative position "
    "of ground objects still recoverable.\n"
    "    Unreliable: direct-under view becomes oblique, so anything "
    "physically beneath the drone is seen from the side.\n"
    "  gimbal pitch ≲ 30 (near-horizon):\n"
    "    Reliable: long-range facade reads, skyline silhouette, "
    "far-field signage on tall buildings.\n"
    "    Unreliable: ground objects directly under the drone fall "
    "outside the FOV.\n"
    "  Hard at any pitch: text legibility on small signs; small "
    "entity counts ±1 (SAM may merge a tight cluster of N objects "
    "into one mask or split one into N+1).\n"
    "When an operator description references an attribute the current "
    "pitch makes unreliable, do not penalise the verdict for its "
    "absence."
)


_REGISTRY: dict[str, SensorSpec] = {
    "gimbal_1008_90": SensorSpec(
        name="gimbal_1008_90",
        intrinsics=_GIMBAL_1008_INTRINSICS,
        mount_pitch_deg=0.0,
        max_range_m=float("inf"),
        min_range_m=0.3,
        world_yaw_deg=0.0,
        depth_subsample=1,
        body_offset_x=0.0,
        body_offset_y=0.0,
        body_offset_z=0.0,
        description=_GIMBAL_1008_90_DESCRIPTION,
    ),
}


def list_sensors() -> list[str]:
    """Return every registered sensor name (for CLI help and error
    messages)."""
    return sorted(_REGISTRY.keys())


def resolve_sensor(spec: str | None) -> SensorSpec | None:
    """Turn ``cfg.sensor`` into a ``SensorSpec``.

    Accepts:
    * ``None`` or empty -> returns ``None``.
    * Registered string name -> looks up the registry.
    """
    if spec is None or spec == "":
        return None
    if spec in _REGISTRY:
        return _REGISTRY[spec]
    raise ValueError(
        f"Unknown sensor {spec!r}. Registered sensors: {list_sensors()}"
    )
