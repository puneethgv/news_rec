# ─────────────────────────────────────────────
# Multi-stage Dockerfile for the Recommender API
# ─────────────────────────────────────────────
FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system deps (for numpy/torch wheels)
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# ── dependency layer (cached separately from source) ──
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── source layer ──
COPY . .

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
