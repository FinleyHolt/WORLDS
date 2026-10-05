# third_party

## `citynav/`: the CityNav benchmark (git submodule)

The upstream **CityNav** benchmark of Lee et al., 2024
([arXiv:2406.14240](https://arxiv.org/abs/2406.14240)), pinned as a git
submodule of a pin-availability fork of
[`water-cookie/citynav`](https://github.com/water-cookie/citynav).

WORLDS imports nothing from it at run time. It uses the submodule three ways:

- `rasterize.py` bakes the 0.1 m/px RGBD rasters the orthographic observation
  is cropped from (`scripts/bake_data.sh` step 1).
- `gsamllavanav/evaluate.py` is the parity reference for the scoring in
  `worlds/bench/eval.py`, and `gsamllavanav/mapdata.py` for the per-block
  ground levels in `worlds/bench/ground_levels.py` (both ported under MIT, with
  attribution in the file).
- `gsamllavanav/observation/cropclient.py` defines the view square, pinned in
  [`../tests/test_ortho_observation_geometry.py`](../tests/test_ortho_observation_geometry.py)
  against values captured from it.

Clone with `--recursive` (or run `git submodule update --init`) to populate this
directory.
