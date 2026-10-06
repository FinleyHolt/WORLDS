# third_party

## `citynav/`: the CityNav benchmark (git submodule)

The upstream **CityNav** benchmark of Lee et al., ICCV 2025
([arXiv:2406.14240](https://arxiv.org/abs/2406.14240)), pinned as a git
submodule of [`water-cookie/citynav`](https://github.com/water-cookie/citynav)
at commit `372ecbd1df58b46ffaad91c118c4838b88b87710`.

WORLDS imports nothing from it at run time. It uses the submodule three ways:

- `rasterize.py` bakes the 0.1 m/px RGBD rasters the orthographic observation
  is cropped from (`scripts/bake_data.sh` step 1).
- `gsamllavanav/evaluate.py` is the parity reference for the scoring in
  `benchmarks/citynav/scoring.py`, and `gsamllavanav/mapdata.py` the source of the
  per-block ground levels in `worlds/perception/ortho/ground_level.py` (MIT,
  attributed in that file).
- `gsamllavanav/observation/cropclient.py` defines the view square, pinned in
  [`../tests/perception/test_ortho_observation_geometry.py`](../tests/perception/test_ortho_observation_geometry.py)
  against values captured from it.

Clone with `--recursive` (or run `git submodule update --init`) to populate this
directory.
