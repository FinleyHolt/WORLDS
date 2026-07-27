# The `worlds` env: the benchmark harness and the `worlds-bench` CLI. CPU only;
# the one GPU component (SAM 3.1) is a separate service, see sam.Dockerfile.
#
#   docker build -f docker/worlds.Dockerfile -t worlds:latest .
#
# Data and .env live on the host and are mounted in, because the CityNav
# sources are gated and cannot be redistributed in an image:
#
#   docker run --rm --network host \
#     -v "$CITYNAV_ROOT":/data -v "$PWD/.env":/opt/worlds/.env:ro \
#     -v "$PWD/tiles":/opt/worlds/tiles -v "$PWD/output":/opt/worlds/output \
#     -e CITYNAV_ROOT=/data worlds:latest worlds-bench --check
FROM mambaorg/micromamba:2.0.5-ubuntu22.04

# environment.lock.yml is a fully pinned linux-64 solve; environment.yml is the
# portable spec. Building from the lock is what makes this image reproducible.
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.lock.yml /tmp/env.yml
RUN micromamba install -y -n base -f /tmp/env.yml && micromamba clean -afy

# Put the env on PATH for the build. The base image's MAMBA_DOCKERFILE_ACTIVATE
# arg would do this via a custom SHELL, which podman ignores under the OCI image
# format; the env then appears empty and every RUN below silently uses the
# system python. The entrypoint still handles activation at run time.
ENV PATH=/opt/conda/bin:$PATH

# cupy is required to run episodes (the runtime detection merge has no numpy
# path) and is kept out of environment.yml because the right build is CUDA
# specific. An image is a fixed platform, so it can commit to one: this pins
# the CUDA 12 build. Running episodes therefore needs a GPU passed in
# (--gpus all); --check and the data bake still work without one.
# cupy from conda-forge rather than the pip wheel. The wheel loads NVRTC and
# cuBLAS at runtime without declaring them, so a pip install leaves an import
# that succeeds and kernels that fail; adding the nvidia-*-cu12 wheels then
# scatters the libraries under site-packages/nvidia and cupy cannot auto-detect
# a CUDA root. The conda-forge package pulls a coherent CUDA runtime, which is
# what the rest of this image already uses.
RUN micromamba install -y -n base -c conda-forge cupy && micromamba clean -afy

COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/worlds
WORKDIR /opt/worlds
RUN pip install -e . --no-deps

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["worlds-bench", "--check"]
