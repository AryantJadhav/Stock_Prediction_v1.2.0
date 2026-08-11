# Branch B image -- same shipping philosophy as Branch A's Dockerfile: the
# source is COPY'd in (not bind-mounted), so the image alone is runnable on a
# second machine without also copying a folder and keeping the two in step.
#
# Branch B needs a real Python 3.12 + CUDA-matched PyTorch environment.
# requirements.txt says so explicitly, and it is not optional: on this PC the
# global Python 3.14 interpreter could not even import pytorch-forecasting
# (no wheels published for it yet), which is exactly the class of environment
# drift a Docker image exists to remove.
#
# Build:  docker build -t branch-b:latest .
# Run:    docker run --gpus all -v <host>/artifacts:/branch-b/artifacts
#                                -v <host>/data:/branch-b/data branch-b:latest

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

LABEL org.opencontainers.image.title="branch-b" \
      org.opencontainers.image.description="Branch B Temporal Fusion Transformer: strategic multi-horizon forecasting" \
      org.opencontainers.image.source="Stock_Prediction_v1.2.0/branch-b"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Baked in so the container needs no configuration -- same reasoning and same
# tradeoff as Branch A's Dockerfile: docker history/inspect show every ENV to
# anyone who can pull, so this repository must stay PRIVATE on Docker Hub, and
# the password must be rotated if it is ever made public.
#
# export_mysql.py/data.py's setting() also accepts BRANCH_A_MYSQL_* as a
# fallback, but BRANCH_B_* is set directly so this image does not depend on
# Branch A's variables also being present.
ENV BRANCH_B_MYSQL_HOST=host.docker.internal \
    BRANCH_B_MYSQL_PORT=3307 \
    BRANCH_B_MYSQL_DATABASE=stock_data \
    BRANCH_B_MYSQL_USER=root \
    BRANCH_B_MYSQL_PASSWORD=Madhura@2105

WORKDIR /branch-b

# Dependencies before source, in their own layer, so editing branch_b/*.py
# does not invalidate the pip cache on every rebuild.
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# Confirms the base image's torch was not disturbed by the install above, and
# that CUDA is visible to it. Runs at BUILD time, where there is no GPU, so it
# checks the CUDA-enabled build rather than an actual device -- the same
# build-time-vs-run-time distinction Branch A's Dockerfile uses for cuDNN.
RUN python -c "\
import torch; \
print('torch', torch.__version__, 'cuda build:', torch.version.cuda); \
assert torch.version.cuda is not None, 'torch was reinstalled without CUDA support'"

COPY branch_b/ ./branch_b/
COPY README.md BRANCH_B_GUIDE.md ./
COPY docker-entrypoint.sh /usr/local/bin/branch-b-entrypoint.sh
RUN chmod +x /usr/local/bin/branch-b-entrypoint.sh

# Mount points exist in the image so a missing -v is an obviously empty folder
# rather than a path error partway through a run. NEVER baked in: the per-stock
# Parquet corpus and shards are large and rebuildable from MySQL, and the
# trained checkpoint is the one output worth keeping outside the container's
# writable layer.
RUN mkdir -p /branch-b/artifacts /branch-b/data

# Fail visibly if the GPU was not passed through (--gpus all missing), rather
# than training on CPU for hours and reporting it as a slow run.
HEALTHCHECK --interval=30s --timeout=15s --retries=1 \
  CMD python -c "import torch; assert torch.cuda.is_available()" || exit 1

# Runs export (once) -> build shards -> train, end to end, with zero arguments
# needed -- see docker-entrypoint.sh for what each stage does and why it is
# safe to re-run after a stop. Override BRANCH_B_EPOCHS / BRANCH_B_TRAIN_START
# / BRANCH_B_TRAIN_END / BRANCH_B_CHUNK_MONTHS / BRANCH_B_BATCH_SIZE with -e at
# run time to change defaults without a rebuild.
CMD ["/usr/local/bin/branch-b-entrypoint.sh"]
