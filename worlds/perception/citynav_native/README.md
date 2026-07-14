# worlds/perception/citynav_native — byte-faithful CityNav observation

The byte-faithful upstream CityNav observation backend: the orthographic,
yaw-rotated, altitude-dependent nadir crop the paper-comparable run reads (the
only observation backend this release ships). Vendored from upstream CityNav —
see `VENDOR.md` for provenance.

- `adapter.py` — the public `crop_citynav_native` surface plus the
  `upstream_yaw_rad` mapping (both pinned by the geometry-parity gate).
- `_upstream.py` — the vendored upstream crop math, kept verbatim.
- `ground_level.py` — per-block ground elevation used for AGL-aware crops.

Byte-faithful: the crop geometry is fixed against upstream so the run stays
paper-comparable; do not change the crop math without re-pinning the parity gate.
