# third_party

External code WORLDS depends on but does not author, pinned so evaluation is
reproducible.

## `citynav/` — the CityNav benchmark (git submodule)

The upstream **CityNav** benchmark of Lee et al., 2024
([arXiv:2406.14240](https://arxiv.org/abs/2406.14240)), pinned as a git
submodule. Its Python package is named `gsamllavanav` (the authors' original
grounded-SAM + LLaVA navigation baseline); WORLDS does **not** use that baseline
— it imports only three things from the package so that its inputs match the
official benchmark byte-for-byte:

- `gsamllavanav.observation.cropclient` — the nadir observation renderer (the
  0.1 m/px orthographic crop the agent sees).
- `gsamllavanav.space` — the pose and view-area geometry.
- `gsamllavanav.mapdata` — the per-block ground-level tables.

Everything else in the submodule is upstream's own training/eval code and is not
imported.

The submodule URL points at a pin-availability fork of
[`water-cookie/citynav`](https://github.com/water-cookie/citynav) carrying a
small, enumerated set of path/rasterizer patches. The byte-faithful observation
warp (`cropclient.py`) is verified untouched against the upstream commit. The
patch inventory and the WORLDS-side adapter that wraps it are documented in
[`../worlds/perception/citynav_native/VENDOR.md`](../worlds/perception/citynav_native/VENDOR.md).

Clone with `--recursive` (or run `git submodule update --init`) to populate this
directory.
