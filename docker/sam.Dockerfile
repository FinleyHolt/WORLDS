# The `worlds-sam` env: the SAM 3.1 perception service. Needs a GPU at run time.
# The conda pytorch-cuda build ships its own CUDA runtime, so this needs only
# the host driver via `--gpus all`, not a CUDA base image.
#
#   docker build -f docker/sam.Dockerfile -t worlds-sam:latest .
#   docker run --rm --gpus all -p 8772:8772 \
#     -v ~/.cache/huggingface:/home/mambauser/.cache/huggingface \
#     -e HF_TOKEN worlds-sam:latest
#
# The facebook/sam3.1 weights are gated and are NOT baked into the image. Mount
# a warm Hub cache as above, or pass HF_TOKEN and let the first start download
# them.
FROM mambaorg/micromamba:2.0.5-ubuntu22.04

COPY --chown=$MAMBA_USER:$MAMBA_USER serving/sam/environment.lock.txt /tmp/env.txt
RUN micromamba install -y -n base --file /tmp/env.txt && micromamba clean -afy

# Put the env on PATH for the build. The base image's MAMBA_DOCKERFILE_ACTIVATE
# arg would do this via a custom SHELL, which podman ignores under the OCI image
# format; the env then appears empty and every RUN below silently uses the
# system python. An absolute path to pip is not enough on its own, because pip
# shells out to `git` by PATH to resolve the URL below. The entrypoint still
# handles activation at run time.
ENV PATH=/opt/conda/bin:$PATH

# The FAIR sam3 package is not on any index, so it comes from git. Pinned by
# sha: an unpinned branch install would make this image build differently over
# time, which is the thing the lock files exist to prevent. This is the
# revision the image was verified against, which is not a claim about the
# revision the paper used.
ARG SAM3_REV=46957e47805eaa273f4aa7bbbd25a88bca9108ce
RUN pip install "git+https://github.com/facebookresearch/sam3.git@${SAM3_REV}"

COPY --chown=$MAMBA_USER:$MAMBA_USER serving /opt/worlds/serving
COPY --chown=$MAMBA_USER:$MAMBA_USER scripts /opt/worlds/scripts
WORKDIR /opt/worlds

EXPOSE 8772
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["bash", "scripts/serve_sam.sh"]
