# Branch A image -- self-contained, portable to a second machine.
#
# Pinned to a TensorFlow GPU image rather than installing CUDA by hand: the
# image ships TF, CUDA and cuDNN as a tested set, which removes the class of
# failure that cost real time on the workstation -- CUDA wheels installed but
# not on the loader path, TensorFlow silently registering zero GPUs and running
# on CPU while looking like a slow GPU.
#
# WHAT CHANGED, AND WHY
#
# The previous version deliberately did NOT copy the source in; it was bind-
# mounted at run time so edits took effect without a rebuild. That is the right
# trade-off for one developer on one machine, and the wrong one for shipping to
# a second PC: the image alone is then not runnable, and "copy the image" turns
# into "copy the image AND the folder AND keep them in step". Divergence between
# the two is silent, and it shows up as a training run that used code you did
# not think you were running.
#
# So the source is now COPY'd in. The image is the unit of shipping.
#
# The dev workflow is not lost: bind-mounting over /branch-a/app still shadows
# the baked copy, so `run_docker.sh --dev` behaves exactly as before.
#
# ARTIFACTS ARE STILL NEVER BAKED IN. They are written to /branch-a/artifacts,
# which must be a host bind mount -- otherwise everything a run produces lives
# in the container's writable layer and is destroyed by `docker run --rm`.
# `python -m app.preflight` fails loudly if that mount is missing.
#
# Build:  docker build -t branch-a:latest .
# Run:    see run_docker.sh  /  DOCKER.md

FROM tensorflow/tensorflow:2.21.0-gpu

# Labels are how the second machine answers "what is this image and does it
# match the repo?" without unpacking it.
LABEL org.opencontainers.image.title="branch-a" \
      org.opencontainers.image.description="Branch A GAF-CNN tactical classifier: dataset build, training, inference" \
      org.opencontainers.image.source="Stock_Prediction_v1.2.0/branch-a"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=1 \
    BRANCH_A_ARTIFACTS=/branch-a/artifacts

# Baked in so the container needs no configuration at all -- it can be started
# from Docker Desktop's play button with nothing typed. Anything passed with -e
# at run time still wins, so the laptop (port 3306) overrides these without
# needing a second image.
#
# THE PASSWORD IS IN THE IMAGE. `docker history` and `docker inspect` show every
# ENV to anyone who can pull, so this repository must stay PRIVATE on Docker
# Hub, and the password must be rotated if it is ever made public.
ENV BRANCH_A_MYSQL_HOST=host.docker.internal \
    BRANCH_A_MYSQL_PORT=3307 \
    BRANCH_A_MYSQL_DATABASE=stock_data \
    BRANCH_A_MYSQL_USER=root \
    BRANCH_A_MYSQL_PASSWORD=Madhura@2105

WORKDIR /branch-a

# Dependencies first, in their own layer, so editing source does not invalidate
# the pip cache. requirements-docker.txt deliberately omits tensorflow: the base
# image already ships a build matched to its CUDA and cuDNN, and naming it here
# invites pip to swap in a generic wheel whose CUDA expectations differ.
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# --- CUDA libraries --------------------------------------------------------
#
# The base image ships cuDNN 8.9.6 under /usr/lib/x86_64-linux-gnu, but
# TensorFlow 2.21 is built against cuDNN 9. The mismatch does NOT announce
# itself as a version problem. TF reports:
#
#   Failed to determine cuDNN version: CUDNN_STATUS_INTERNAL_ERROR
#   Cannot dlopen some GPU libraries ... Skipping registering GPU devices
#
# and then trains on CPU. Everything runs, nothing errors, and the only symptom
# is that a job takes nine hours instead of one -- which reads as "this model is
# heavy" rather than "the GPU is not being used". This is the single most
# expensive failure mode in the project and it has now cost time twice.
#
# The fix is the one already proven on this hardware in run_phase1.sh: take the
# CUDA libraries from the pip wheels, which are matched to the TensorFlow build
# by the [and-cuda] extra, rather than from the system packages.
#
# The version is pinned to the base image's own TensorFlow, so pip adds the CUDA
# extras and leaves TF itself untouched. An unpinned install here would let pip
# swap the tested TF build for a generic wheel -- reintroducing the mismatch in a
# new form.
RUN pip install --no-cache-dir "tensorflow[and-cuda]==2.21.0"

# Wheel libraries live in site-packages/nvidia/<component>/lib, which is not on
# the loader path. Symlinking them into one directory that LD_LIBRARY_PATH names
# FIRST does two things: makes them findable, and shadows the stale cuDNN 8 in
# /usr/lib/x86_64-linux-gnu so the wrong version cannot win.
#
# A fixed directory rather than a computed LD_LIBRARY_PATH because ENV cannot
# take the output of a RUN -- and a path baked in at build time cannot drift at
# run time, which is what makes this reproducible on the second machine.
RUN python -c "\
import glob, os, nvidia; \
root = os.path.dirname(nvidia.__file__); \
dest = '/opt/nvidia-libs'; \
os.makedirs(dest, exist_ok=True); \
libs = glob.glob(os.path.join(root, '*', 'lib', '*.so*')); \
[os.symlink(p, os.path.join(dest, os.path.basename(p))) for p in libs \
   if not os.path.exists(os.path.join(dest, os.path.basename(p)))]; \
print('linked', len(libs), 'CUDA libraries into', dest)" \
 && echo /opt/nvidia-libs > /etc/ld.so.conf.d/000-nvidia-pip.conf \
 && ldconfig

ENV LD_LIBRARY_PATH=/opt/nvidia-libs:${LD_LIBRARY_PATH}

# Confirm cuDNN 9 is now the one that resolves. This runs at BUILD time, where
# there is no GPU, so it deliberately checks the library rather than the device:
# a build that silently produced a cuDNN-8 image would defer the failure to a
# training run hours later.
RUN python -c "\
import ctypes, ctypes.util; \
lib = ctypes.CDLL('libcudnn.so.9'); \
version = lib.cudnnGetVersion(); \
print('cuDNN runtime version:', version); \
assert version >= 90000, 'expected cuDNN 9, got %s' % version"

# --- rclone ----------------------------------------------------------------
#
# For uploading each company's TFRecords to cloud storage as it is built, so a
# machine with 1 TB of disk can produce 5 TB of datasets.
#
# The official binary rather than `apt-get install rclone`: Ubuntu 22.04 ships
# rclone 1.53, from 2020, and Google Drive's API has moved on since. An outdated
# client fails in ways that look like authentication problems.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl unzip ca-certificates \
 && curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip \
 && unzip -j /tmp/rclone.zip '*/rclone' -d /usr/local/bin \
 && chmod +x /usr/local/bin/rclone \
 && rm -rf /tmp/rclone.zip /var/lib/apt/lists/* \
 && rclone version

# Source last: it is the layer that changes most often, so it sits at the end
# where a rebuild costs seconds rather than re-resolving every wheel.
COPY app/ ./app/
COPY tests/ ./tests/
COPY README.md ./

# The mount point exists in the image so a missing -v is a clearly empty folder
# rather than a path error partway through a build.
RUN mkdir -p /branch-a/artifacts

# Fail visibly if the GPU was not passed through, rather than training on CPU
# for hours and reporting it as a slow run.
HEALTHCHECK --interval=30s --timeout=15s --retries=1 \
  CMD python -c "import tensorflow as tf; assert tf.config.list_physical_devices('GPU')" || exit 1

# The full per-company cycle is the default, so starting the container -- from
# the command line or from Docker Desktop's play button -- just works:
#
#   build TFRecords -> train every timeframe -> upload models -> delete data
#
# Previously this defaulted to the preflight, which meant every real run had to
# spell out the module and its arguments. The preflight is still one word away:
#
#   docker run --rm branch-a:latest python -m app.preflight
# --cache memory avoids re-reading and re-decoding every TFRecord shard from
# disk on each of the 20 epochs -- the dataset is decoded once and kept in RAM
# for the rest of training. --cache-limit-gb caps this per timeframe so the
# handful of very liquid, long-history stocks whose dataset would not fit
# fall back to an on-disk cache (still far cheaper than raw disk reads) rather
# than exhausting host RAM. 20 GB leaves headroom on a 64 GB host alongside
# everything else train_all.py and Docker itself are holding.
CMD ["python", "-m", "app.train_all", \
     "--experiment", "full", \
     "--epochs", "20", \
     "--batch-size", "128", \
     "--cache", "memory", \
     "--cache-limit-gb", "20", \
     "--models-remote", "gdrive:branch-a/models"]
