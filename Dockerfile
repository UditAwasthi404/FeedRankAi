# ==========================================
# Build stage
# ==========================================
FROM python:3.12-slim AS builder

WORKDIR /build

# Install system dependencies needed for compiling C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python package installer updates
RUN pip install --no-cache-dir -U pip setuptools wheel

# Install dependencies into a wheels directory
COPY pyproject.toml requirements.txt ./
RUN pip wheel --no-cache-dir --wheel-dir /build/wheels -r requirements.txt

# ==========================================
# Final execution stage
# ==========================================
FROM python:3.12-slim

WORKDIR /app

# Install runtime system requirements (like libgomp for FAISS CPU)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy wheels from builder and install them
COPY --from=builder /build/wheels /app/wheels
RUN pip install --no-cache-dir /app/wheels/* && rm -rf /app/wheels

# Create application workspace directory structure and non-root users
RUN useradd -u 8888 -m appuser && \
    mkdir -p /app/data/raw /app/data/processed /app/data/models /app/experiments /app/logs && \
    chown -R appuser:appuser /app

USER appuser

# Copy package, configurations, and entry points
COPY --chown=appuser:appuser feedrankai/ ./feedrankai/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser pyproject.toml README.md ./

# Expose API port
EXPOSE 8000

ENV PYTHONUNBUFFERED=1
ENV APP_ENV=production

# Run FastAPI using uvicorn factory method
CMD ["uvicorn", "feedrankai.app.api.main:create_app", "--host", "0.0.0.0", "--port", "8000", "--factory"]
