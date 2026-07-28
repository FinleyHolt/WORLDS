# Container images

One image per environment, mirroring the three conda envs rather than replacing
them. Each builds from that env's pinned lock file, so a rebuild next year
resolves the same packages as today's.

| Image | Env it mirrors | Built from | GPU |
| --- | --- | --- | --- |
| `worlds` | `worlds` | `environment.lock.yml` | no |
| `worlds-sam` | `worlds-sam` | `serving/sam/environment.lock.txt` | yes |
| `worlds-rasterize` | `rasterize` | `scripts/rasterize.lock.yml` | no |

Build from the repo root, not from this directory:

```bash
docker build -f docker/worlds.Dockerfile    -t worlds:latest .
docker build -f docker/sam.Dockerfile       -t worlds-sam:latest .
docker build -f docker/rasterize.Dockerfile -t worlds-rasterize:latest .
```

`podman build` works identically and is what these were verified with. Two
podman notes, both learned the hard way: it stages image blobs in `TMPDIR`
during commit, so `export TMPDIR=` somewhere with a few GB free before building
the SAM image, and its rootless storage lives under `graphRoot` from
`podman info`.

## What is not in the images

The CityNav sources and the gated `facebook/sam3.1` weights. Neither is
redistributable, so both are mounted or downloaded at run time. The images
carry software only.

## Running

Perception (GPU). The conda `pytorch-cuda` build ships its own CUDA runtime, so
this needs the host driver and no CUDA base image:

```bash
docker run --rm --gpus all -p 8772:8772 \
  -e HF_HOME=/hf -v ~/.cache/huggingface/hub:/hf/hub:ro \
  worlds-sam:latest
```

That reuses a warm Hub cache. To let the container download the gated weights
itself instead, drop the mount and pass `-e HF_TOKEN`.

Mount the `hub` subdirectory, not the whole `~/.cache/huggingface`. The cache
root also holds `token`, written mode 600 for your user, which the container
user cannot read; `huggingface_hub` then raises `PermissionError` rather than
falling back to anonymous access. `/health` still returns `ok` when that
happens, because the checkpoint loads lazily, so the failure does not appear
until the first `/segment` returns 500. Check `torch_allocated_gb` in `/health`:
it is `0.0` when the model never loaded.

The benchmark, pointed at that server and at your data:

```bash
docker run --rm --network host --gpus all --user $(id -u):$(id -g) \
  -v "$CITYNAV_ROOT":/data:ro -v "$PWD/tiles":/tiles \
  -v "$PWD/output":/opt/worlds/output \
  -e CITYNAV_ROOT=/data -e SEARCH_CITYNAV_TILES=/tiles \
  -e SAM_VIDEO_SERVER_URL=http://127.0.0.1:8772 \
  -e LLM_BASE_URL -e LLM_MODEL -e LLM_API_KEY \
  worlds:latest worlds-bench --check
```

Swap `--user` for `--userns=keep-id` under rootless podman, see below.

Two things that are easy to get wrong here:

- **The benchmark image needs a GPU** (`--gpus all`, or `--device
  nvidia.com/gpu=N` under podman). cupy is not optional for running episodes,
  only for the bake. `--check` and the data bake run fine without one.
- **The tiles mount must be writable**, not `:ro`. The classmap is built on
  first use and cached next to the tiles as `<tile>_classmap.npz`. On a
  read-only mount the episode still completes, but it logs `classmap install
  failed` and silently falls back to a 2D matcher, which is not the path the
  result was produced with. Only the data mount is safe to keep `:ro`.

`--check` is the default command, so it runs with no arguments. Swap it for
`worlds-bench --split test_unseen --limit 1` once the checks pass.

Step 1 of the data bake, which is the only reason the `rasterize` env exists:

```bash
docker run --rm -v "$CITYNAV_ROOT":/data:z worlds-rasterize:latest \
  python third_party/citynav/rasterize.py /data/raw_ply /data/data/rgbd_upstream
```

Then run steps 2 and 3 from the `worlds` image or the `worlds` env.

## Writing results back to the host

The images run as `mambauser` (uid 57439), which does not own your host
directories, so a bare `docker run` cannot write `output/`. Add the flag your
runtime needs:

| Runtime | Flag |
| --- | --- |
| podman (rootless) | `--userns=keep-id` |
| docker (rootful) | `--user $(id -u):$(id -g)` |

Read-only mounts (`:ro` for the data and tiles) need neither. Under
`--userns=keep-id` the written files land owned by a subuid rather than by you,
which is normal for rootless podman and does not affect readability.

## Do not bypass the entrypoint

`--entrypoint` skips the micromamba activation that sets `PROJ_DATA`,
`GDAL_DATA` and the rest. Geospatial calls then emit `pj_obj_create: Open of
/opt/conda/share/proj failed` and silently lose their coordinate reference
data. Pass a command instead of overriding the entrypoint.

## Verified

On a 4x L40S host, podman 5.8.1:

- `worlds`: a full `worlds-bench --split test_unseen --limit 1` completed in
  292 s against CityNav data baked by this repo, the `worlds-sam` image, and a
  vLLM endpoint serving Qwen3.6-35B-A3B. It wrote `predictions.jsonl` and
  `summary.json` and exited 0 (n=1, NE 29.18, OSR 1.0, SR 0.0; a single episode
  is 0 or 1, see the README). `--check` reports all five legs green.
- `worlds-rasterize`: rasterizing `birmingham_block_0.ply` (336 MB) produces a
  `.png` and `.tif` **byte-identical** (md5) to the rasters baked from the same
  input in May, so the pinned pdal/rasterio stack is faithful to the original
  bake.
- `worlds-sam`: serves `facebook/sam3.1` on GPU (`device: cuda`, `dtype:
  bfloat16`, `torch_allocated_gb: 3.3` once warm). A `/segment` call over a
  1024x1024 crop of a baked CityNav raster returned 33 detections, the highest
  scoring one `building` at 0.801 with a packed mask. `/health` alone is not
  sufficient evidence here, for the lazy-load reason described above.
