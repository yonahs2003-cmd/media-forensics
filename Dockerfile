# ── Multi-stage Dockerfile for Media Authenticity Engine ──
# Builds a production-ready image with the FastAPI backend.
#
# Build:  docker build -t media-forensics .
# Run:    docker run -p 8000:8000 media-forensics
#
# For GPU inference, use nvidia/cuda base and --gpus flag.

# ── Stage 1: Build dependencies ──
FROM python:3.12-slim AS builder

WORKDIR /app

# Install system dependencies for OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1-mesa-glx libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Production image ──
FROM python:3.12-slim

WORKDIR /app

# System libs needed at runtime by opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1-mesa-glx libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY .env.example ./.env.example

WORKDIR /app/backend

# Create required directories
RUN mkdir -p uploads models data

# Environment defaults
ENV LOG_LEVEL=INFO \
    SECURE_MODE=true \
    UPLOAD_MAX_AGE_DAYS=30 \
    DB_PATH=/app/backend/data/forensics.db

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run with uvicorn (production settings)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
