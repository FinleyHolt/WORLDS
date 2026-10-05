"""Sensor parameterisation.

One dataclass (`SensorSpec`) carries the camera geometry plus an
operator-readable ``description``; one registry (`_REGISTRY`) and one
constructor (`resolve_sensor`) turn a registered string name into a
fully-populated spec.

On the CityNav path the observation itself is the nadir orthographic
crop (which ignores the intrinsics); the spec's ``description`` is the
LIVE part; it is patched into the system prompt of every LLM agent
that picks visual concepts (parse-compile reasoner, scout subagent), so
``nadir_1008_90``'s description shapes the prompts every scored run is
served. Editing a registered description is a prompt change: record it
in the run manifest.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CameraIntrinsics:
    """A nadir camera's field of view and image dimensions."""

    hfov_deg: float
    vfov_deg: float
    image_width: int
    image_height: int


@dataclass(frozen=True)
class SensorSpec:
    """A registered camera: its intrinsics, which size a live frame's ground
    footprint, and its description. Immutable."""

    name: str
    intrinsics: CameraIntrinsics
    description: str = ""
    """Operator-readable summary of what this rig observes and what it
    does NOT observe. Patched into the system prompt of every LLM agent
    that picks visual concepts (parse-compile reasoner, scout subagent) so
    the agent does not request SAM segmentations the geometry cannot
    confirm. Every entry in ``_REGISTRY`` populates this field."""


_NADIR_1008_INTRINSICS = CameraIntrinsics(
    hfov_deg=90.0, vfov_deg=90.0, image_width=1008, image_height=1008
)

_NADIR_1008_90_DESCRIPTION = (
    "RGB, 1008×1008 square FOV (90° HFOV × 90° VFOV). The view is "
    "always straight down: an altitude-driven orthographic nadir crop, "
    "north-up.\n\n"
    "OBSERVABILITY (use this to judge whether absent attributes are "
    "evidence-against vs simply not-surfaceable):\n"
    "  Reliable: roof colour, roof shape, roof material; ground-level "
    "objects directly beneath (cars, dumpsters, road markings, "
    "footpaths); footprint shape of buildings and parking lots; "
    "top-down spatial relations (north-of, south-of, between).\n"
    "  Unreliable: wall colour, facade detail, storey count, vertical "
    "extent — nothing vertical faces the camera.\n"
    "  Hard: text legibility on small signs; small entity counts ±1 "
    "(SAM may merge a tight cluster of N objects into one mask or split "
    "one into N+1).\n"
    "When an operator description references an attribute a top-down view "
    "cannot surface, do not penalise the verdict for its absence."
)


_ARCHER_IMX290_NADIR_INTRINSICS = CameraIntrinsics(
    hfov_deg=90.0, vfov_deg=73.7398, image_width=1024, image_height=768
)

_ARCHER_IMX290_NADIR_DESCRIPTION = (
    "RGB, 1024x768 (90 deg HFOV x 73.7 deg VFOV), a nadir camera on a "
    "quadrotor at about 70 m above ground: each frame covers a ground "
    "rectangle about 140 m across track by 105 m along track, at about "
    "14 cm per pixel.\n\n"
    "OBSERVABILITY (use this to judge whether absent attributes are "
    "evidence-against vs simply not-surfaceable):\n"
    "  Reliable: roof colour, roof shape, roof material; ground-level "
    "objects directly beneath (cars, dumpsters, road markings, "
    "footpaths, pitch markings); footprint shape of buildings and "
    "parking lots; top-down spatial relations (north-of, south-of, "
    "between).\n"
    "  Unreliable: wall colour, facade detail, storey count, vertical "
    "extent; nothing vertical faces the camera.\n"
    "  Hard: text legibility on small signs; small entity counts +-1 "
    "(SAM may merge a tight cluster of N objects into one mask or split "
    "one into N+1).\n"
    "When an operator description references an attribute a top-down view "
    "cannot surface, do not penalise the verdict for its absence."
)


_REGISTRY: dict[str, SensorSpec] = {
    # The paper's quadrotor camera (IMX290, nadir): the lens is rectified
    # to a 90 deg pinhole and the vertical follows the 4:3 frame.
    "archer_imx290_nadir": SensorSpec(
        name="archer_imx290_nadir",
        intrinsics=_ARCHER_IMX290_NADIR_INTRINSICS,
        description=_ARCHER_IMX290_NADIR_DESCRIPTION,
    ),
    # Straight down, matching the name. Its intrinsics are inert on the
    # ortho crop path (the crop is orthographic and carries no sensor).
    "nadir_1008_90": SensorSpec(
        name="nadir_1008_90",
        intrinsics=_NADIR_1008_INTRINSICS,
        description=_NADIR_1008_90_DESCRIPTION,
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
