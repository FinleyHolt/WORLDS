# The `rasterize` env: step 1 of the data bake only. Exists because pdal is
# conda-forge-only and is not a runtime dependency of the benchmark.
#
#   docker build -f docker/rasterize.Dockerfile -t worlds-rasterize:latest .
#   docker run --rm -v "$CITYNAV_ROOT":/data worlds-rasterize:latest \
#     python third_party/citynav/rasterize.py /data/raw_ply /data/data/rgbd_upstream
#
# Equivalently, point the bake at this image's python by running the whole of
# scripts/bake_data.sh on the host with RASTERIZE_ENV set to a conda env; the
# image is the alternative for hosts where the pdal solve is the problem.
FROM mambaorg/micromamba:2.0.5-ubuntu22.04

COPY --chown=$MAMBA_USER:$MAMBA_USER scripts/rasterize.lock.yml /tmp/env.yml
RUN micromamba install -y -n base -f /tmp/env.yml && micromamba clean -afy

ARG MAMBA_DOCKERFILE_ACTIVATE=1
COPY --chown=$MAMBA_USER:$MAMBA_USER third_party/citynav/rasterize.py /opt/worlds/third_party/citynav/rasterize.py
WORKDIR /opt/worlds

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["python", "third_party/citynav/rasterize.py", "--help"]
