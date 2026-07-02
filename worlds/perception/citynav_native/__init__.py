"""Byte-faithful upstream CityNav observation backend (water-cookie/citynav).

See VENDOR.md for provenance. The public surface is ``crop_citynav_native``
plus the ``upstream_yaw_rad`` mapping (pinned by the geometry-parity gate).
"""

from .adapter import CitynavNativeCrop, crop_citynav_native, upstream_yaw_rad

__all__ = ["CitynavNativeCrop", "crop_citynav_native", "upstream_yaw_rad"]
