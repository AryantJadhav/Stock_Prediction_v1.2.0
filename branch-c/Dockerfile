# Production Dockerfile for Branch C — Transductive LSTM Memory Branch
# Target tag: aryant050/branch-c:tlstm-v1

FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

LABEL maintainer="Aryant Jadhav <aryant050>"
LABEL branch="C"
LABEL model="Multi-Timeframe Transductive LSTM"
LABEL version="tlstm-v1"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH="/app:${PYTHONPATH}"

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy Branch C codebase, configs, tests, and documentation
COPY branch_c /app/branch_c
COPY data_pipeline /app/data_pipeline
COPY configs /app/configs
COPY tests /app/tests
COPY docs /app/docs
COPY README.md /app/README.md
COPY run_branch_c.py /app/run_branch_c.py

# Create mount points for external data and artifacts
RUN mkdir -p /app/data /app/artifacts

# Default entrypoint
ENTRYPOINT ["python", "/app/run_branch_c.py"]
CMD ["--help"]
