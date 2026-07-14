# Upstream CityNav dependency (pinned)

Source: **water-cookie/citynav** (package `gsamllavanav`), MIT licensed.
Paper: *CityNav: Language-Goal Aerial Navigation Dataset*, arXiv 2406.14240.

The `observation_backend: citynav_native` path runs **upstream's own
code**: the upstream repo is a git submodule pinned at a known commit
under `third_party/citynav` (see `.gitmodules`; the exact SHA is
recorded in this repo's git tree). The submodule URL points at the fork
`FinleyHolt/citynav`, which mirrors `water-cookie/citynav` (availability
insurance so the pin resolves even if upstream moves or disappears) and
applies a small, enumerated set of path/rasterizer patches on top of the
`init` mirror commit:

* `gsamllavanav/defaultpaths.py` + `vlnce/defaultpaths.py`: point
  `ORTHO_IMAGE_DIR` at `data/rgbd` (drop the `ortho_projection_images`
  subdir) so the raster path matches this repo's baked layout.
* `rasterize.py` (repo root) + `scripts/rasterize.sh`,
  `scripts/download_data.sh`: add the standalone PDAL/GDAL rasterizer
  script and its wiring.
* removed the `gsamllavanav/replacements/` LLaVA/SEEM/SoM model-stack
  stubs (never imported by the `citynav_native` backend).

**The byte-faithful observation code path
(`gsamllavanav/observation/cropclient.py`) is verified untouched** —
`git diff <init> HEAD -- gsamllavanav/observation/cropclient.py` is
empty — so the observation warp is bit-identical to upstream. Upstream
ships no Python packaging (no `pyproject.toml`, no `__init__.py`), so it
cannot be pip-installed; `_upstream.py` puts the checkout on `sys.path`
and its modules import as namespace packages. Override the checkout
location with `CITYNAV_UPSTREAM_DIR`.

## What we use from upstream

| Module | Used for |
|--------|----------|
| `gsamllavanav/observation/cropclient.py` | the byte-faithful observation: orthographic, yaw-rotated, altitude-dependent square warp (side = `2·(z − GROUND_LEVEL[map])`), RGB `(224,224)` / depth `(256,256)` via `cv2.warpPerspective`; depth = `pose.z − height_raster`. `adapter.py` rebinds its `ORTHO_IMAGE_DIR` and passes the raster dir explicitly to `load_image_cache`. |
| `gsamllavanav/space.py` | `Pose4D`, `view_area_corners` (view-square geometry). |
| `gsamllavanav/mapdata.py` | `GROUND_LEVEL`, `Bounds`, `MAP_BOUNDS` — re-exported by `ground_level.py` as the single source of truth (also consumed by `worlds/bench/ground_levels.py`). |
| `rasterize.py` (repo root) | the exact upstream PDAL/GDAL rasterizer (0.1 m/px, max-Z height + mean-RGB); `scripts/bake_data.sh` step 1 runs it from the submodule, so the baked rasters are byte-faithful to any upstream user's `data/rgbd`. |

The runtime deps these modules import (`rasterio`, `opencv-python`,
`shapely`, `tqdm`, `numpy`) are declared in this repo's environment;
none of upstream's model stack (GSAM / LLaVA / torch) is imported.

Getting the checkout: `git clone --recursive`, or
`git submodule update --init` in an existing clone.
