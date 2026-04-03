# AbBind-GNN v3 — Production Dockerfile
# Multi-stage build: builder installs heavy deps, runtime is lean

ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── Builder stage ─────────────────────────────────────────────────────────────
FROM base AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU (smaller image; GPU variant: change index-url)
RUN pip install torch==2.2.0+cpu torchvision==0.17.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install PyG CPU
RUN pip install torch-scatter torch-sparse torch-geometric \
    -f https://data.pyg.org/whl/torch-2.2.0+cpu.html

# Copy and install project dependencies
COPY pyproject.toml README.md ./
RUN pip install -e ".[dev]" --no-deps || true

# Install all remaining deps
RUN pip install \
    fastapi>=0.110.0 \
    uvicorn[standard]>=0.27.0 \
    pydantic>=2.6.0 \
    pyyaml>=6.0 \
    omegaconf>=2.3.0 \
    biopython>=1.81 \
    pandas>=2.0.0 \
    numpy>=1.24.0 \
    scipy>=1.11.0 \
    matplotlib>=3.7.0 \
    plotly>=5.18.0 \
    loguru>=0.7.0 \
    requests>=2.31.0 \
    aiofiles>=23.2.1 \
    httpx>=0.26.0 \
    tqdm>=4.66.0 \
    mlflow>=2.10.0 \
    fair-esm>=2.0.0

# ── Runtime stage ──────────────────────────────────────────────────────────────
FROM base AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source
COPY . .

# Create non-root user
RUN useradd --create-home --shell /bin/bash abbind
RUN chown -R abbind:abbind /app
USER abbind

# Create required directories
RUN mkdir -p data/raw data/processed data/synthetic models/checkpoints logs mlruns

# Default environment
ENV USE_ESMFOLD=false \
    USE_SYNTHETIC=false \
    LOG_LEVEL=INFO \
    API_HOST=0.0.0.0 \
    API_PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "abbind_gnn.api.app"]
